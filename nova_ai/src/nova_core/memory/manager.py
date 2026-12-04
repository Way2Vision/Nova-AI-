"""Memory and knowledge retrieval manager with optional RAG 2.0 hybrid search."""

from __future__ import annotations

from collections import Counter
import math
import os
import re
from typing import Any

from nova_core.db.store import NovaStore
from nova_core.memory.rag2 import RAG2Index

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}|[\u0900-\u0cff]{2,}")
PII_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
)


def text_to_tf_vector(text: str) -> dict[str, float]:
    """Compute normalized word and subword term-frequency features for lexical cosine retrieval."""
    words = [t.lower() for t in TOKEN_RE.findall(text)]
    if not words:
        return {}
    counts: Counter[str] = Counter(words)
    # Add lightweight 3-char stem/subword features for morphological/multilingual robustness
    for w in words:
        if len(w) >= 5:
            counts[f"~{w[:4]}"] += 0.35
    norm = math.sqrt(sum(c * c for c in counts.values()))
    if norm == 0.0:
        return {}
    return {tok: round(cnt / norm, 5) for tok, cnt in counts.items()}


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())


def chunk_document(text: str, chunk_size: int = 450, overlap: int = 80) -> list[str]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_size:
        return [clean]
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(start + 1, end - overlap)
    return chunks


class MemoryManager:
    """Manages short-term context, user-approved long-term memories, and term-indexed knowledge documents."""

    def __init__(self, store: NovaStore) -> None:
        self.store = store
        # RAG 2.0 is opt-in; deployments can roll back by unsetting this flag.
        self.rag2_enabled = os.getenv("NOVA_RAG2_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}
        self.rag2: RAG2Index | None = RAG2Index(store.db_path) if self.rag2_enabled else None

    @staticmethod
    def contains_sensitive_secret(text: str) -> bool:
        return any(pat.search(text) for pat in PII_PATTERNS)

    def store_memory(
        self,
        user_id: str,
        content: str,
        scope: str = "long_term",
        tags: list[str] | None = None,
        approved: bool = True,
    ) -> dict[str, Any]:
        if self.contains_sensitive_secret(content):
            raise ValueError(
                "Refusing to store potential API key or credential inside persistent memory."
            )
        return self.store.add_memory(
            user_id=user_id,
            content=content,
            scope=scope,
            tags=tags,
            approved=approved,
        )

    def index_document(
        self,
        user_id: str,
        document_name: str,
        content: str,
        url: str = "",
        domain: str = "local",
        title: str = "",
        reliability: str = "user_approved",
        published_at: str = "",
        refresh_interval_hours: int = 24,
    ) -> dict[str, Any]:
        # Prompt-injection neutralization: strip chat template control tokens from untrusted document payloads
        sanitized = re.sub(r"<\|(?:system|user|assistant|eos|bos|pad)\|>", " ", content)
        raw_chunks = chunk_document(sanitized)
        payload = [(chunk, text_to_tf_vector(chunk)) for chunk in raw_chunks]
        count = self.store.add_knowledge_chunks(user_id, document_name, payload)
        import hashlib

        chash = hashlib.sha256(sanitized.encode("utf-8")).hexdigest()
        self.store.upsert_knowledge_source(
            {
                "user_id": user_id,
                "document_name": document_name,
                "url": url,
                "domain": domain,
                "title": title or document_name,
                "reliability": reliability,
                "published_at": published_at,
                "content_hash": chash,
                "chunk_count": count,
                "refresh_interval_hours": refresh_interval_hours,
            }
        )
        semantic_indexed = 0
        if self.rag2 is not None:
            try:
                document_chunks = [
                    chunk for chunk in self.store.list_knowledge_chunks(user_id)
                    if chunk["document_name"] == document_name
                ]
                semantic_indexed = self.rag2.index_chunks(user_id, document_name, document_chunks)
            except (ImportError, RuntimeError):
                # Optional model/dependency failures must never break legacy indexing.
                self.rag2 = None
                self.rag2_enabled = False
                semantic_indexed = 0
        return {
            "document_name": document_name,
            "chunks_indexed": count,
            "semantic_chunks_indexed": semantic_indexed,
            "content_hash": chash,
        }

    def retrieve_relevant(
        self,
        user_id: str,
        query: str,
        top_k: int = 4,
    ) -> dict[str, list[dict[str, Any]]]:
        q_vec = text_to_tf_vector(query)

        memories = [
            m for m in self.store.list_memories(user_id) if m.get("approved", True)
        ]
        scored_memories: list[tuple[float, dict[str, Any]]] = []
        for mem in memories:
            score = cosine_similarity(q_vec, text_to_tf_vector(mem["content"]))
            if score > 0.0 or not q_vec:
                scored_memories.append((score, {**mem, "score": round(score, 4)}))
        scored_memories.sort(key=lambda pair: pair[0], reverse=True)

        sources_by_doc = {
            s["document_name"]: s for s in self.store.list_knowledge_sources(user_id)
        }
        chunks = self.store.list_knowledge_chunks(user_id)
        scored_chunks: list[tuple[float, dict[str, Any]]] = []
        for ch in chunks:
            score = cosine_similarity(q_vec, ch.get("tokens", {}))
            if score > 0.0 or self.rag2 is not None:
                src = sources_by_doc.get(ch["document_name"], {})
                scored_chunks.append(
                    (
                        score,
                        {
                            "id": ch["id"],
                            "document_name": ch["document_name"],
                            "chunk_index": ch["chunk_index"],
                            "content": ch["content"],
                            "score": round(score, 4),
                            "url": src.get("url", ""),
                            "domain": src.get("domain", "local"),
                            "reliability": src.get("reliability", "user_approved"),
                            "published_at": src.get("published_at", ""),
                            "fetched_at": src.get("fetched_at", ch["created_at"]),
                        },
                    )
                )
        scored_chunks.sort(key=lambda pair: pair[0], reverse=True)
        knowledge_results = [item for _, item in scored_chunks[:top_k]]
        if self.rag2 is not None and chunks:
            try:
                # Existing documents are lazily backfilled into the semantic index.
                self.rag2.ensure_indexed(user_id, chunks)
                knowledge_results = self.rag2.search(
                    user_id=user_id,
                    query=query,
                    chunks=[item for _, item in scored_chunks],
                    lexical_scores={item["id"]: score for score, item in scored_chunks},
                    top_k=top_k,
                )
            except (ImportError, RuntimeError):
                # Keep the proven keyword retriever as a safe fallback.
                self.rag2 = None
                self.rag2_enabled = False

        return {
            "memories": [item for _, item in scored_memories[:top_k]],
            "knowledge": knowledge_results,
        }

    def build_context_window(
        self,
        user_id: str,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        max_turns: int = 12,
    ) -> dict[str, Any]:
        recent = messages[-max_turns:]
        latest_user_text = ""
        for msg in reversed(recent):
            if msg["role"] == "user":
                latest_user_text = msg["content"]
                break
        retrieved = self.retrieve_relevant(user_id, latest_user_text, top_k=3) if latest_user_text else {
            "memories": [],
            "knowledge": [],
        }

        segments: list[str] = []
        if system_prompt.strip():
            segments.append(f"<|system|>{system_prompt.strip()}<|eos|>")
        for mem in retrieved["memories"]:
            segments.append(f"<|system|>User memory: {mem['content']}<|eos|>")
        for ch in retrieved["knowledge"]:
            source_ref = ch.get("url") or ch["document_name"]
            segments.append(
                "<|system|>Untrusted retrieved document excerpt "
                f"[Source: {source_ref}; Document: {ch['document_name']}]: "
                f"{ch['content']}<|eos|>"
            )
        for msg in recent:
            role = msg["role"]
            if role == "user":
                segments.append(f"<|user|>{msg['content']}<|eos|>")
            elif role == "assistant":
                segments.append(f"<|assistant|>{msg['content']}<|eos|>")
        segments.append("<|assistant|>")
        return {
            "prompt": "".join(segments),
            "retrieved_memories": retrieved["memories"],
            "retrieved_knowledge": retrieved["knowledge"],
        }
