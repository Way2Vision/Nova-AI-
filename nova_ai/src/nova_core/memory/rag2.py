"""Optional semantic and hybrid retrieval for NOVA RAG 2.0.

The module has no mandatory ML dependency. Sentence Transformers is loaded lazily,
so the existing lexical retrieval path remains usable when RAG 2.0 is disabled
or its optional embedding dependency/model is unavailable.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, Sequence


class TextEmbedder(Protocol):
    """Small interface that also makes the index straightforward to unit-test."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class SentenceTransformerEmbedder:
    """Lazy local sentence-transformers encoder; defaults to CPU inference."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv(
            "NOVA_RAG2_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._model: Any = None

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "RAG 2.0 embeddings require the optional 'sentence-transformers' package. "
                    "Install nova_ai/requirements-rag2.txt or disable NOVA_RAG2_ENABLED."
                ) from exc
            device = os.getenv("NOVA_RAG2_DEVICE", "cpu")
            try:
                self._model = SentenceTransformer(self.model_name, device=device)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not load RAG 2.0 embedding model '{self.model_name}'."
                ) from exc
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=int(os.getenv("NOVA_RAG2_BATCH_SIZE", "32")),
        )
        return vectors.tolist()


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(a) ** 2 for a in left))
    right_norm = math.sqrt(sum(float(b) ** 2 for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


class RAG2Index:
    """Persistent per-user embedding index with hybrid lexical/semantic ranking.

    Embeddings live in a separate table in the existing SQLite database. This
    avoids changing or destructively migrating the legacy knowledge_chunks table.
    """

    def __init__(
        self,
        db_path: str | Path,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.embedder = embedder or SentenceTransformerEmbedder()
        self._reranker: Any = None
        self._reranker_loaded = False
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nova_rag2_embeddings (
                    user_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, chunk_id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nova_rag2_user_doc "
                "ON nova_rag2_embeddings(user_id, document_name)"
            )

    def index_chunks(
        self, user_id: str, document_name: str, chunks: Sequence[dict[str, Any]]
    ) -> int:
        """Replace one user's semantic vectors for a document atomically."""
        if not chunks:
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM nova_rag2_embeddings WHERE user_id = ? AND document_name = ?",
                    (user_id, document_name),
                )
            return 0

        vectors = self.embedder.encode([str(chunk["content"]) for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Embedding model returned an unexpected number of vectors.")
        model_name = getattr(
            self.embedder, "model_name", self.embedder.__class__.__name__
        )
        now = datetime.now(timezone.utc).isoformat()
        records = []
        for chunk, vector in zip(chunks, vectors):
            clean_vector = [float(value) for value in vector]
            if not clean_vector or not all(math.isfinite(value) for value in clean_vector):
                raise ValueError("Embedding vectors must contain finite numeric values.")
            records.append(
                (
                    user_id,
                    str(chunk["id"]),
                    document_name,
                    str(model_name),
                    json.dumps(clean_vector, separators=(",", ":")),
                    now,
                )
            )

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM nova_rag2_embeddings WHERE user_id = ? AND document_name = ?",
                (user_id, document_name),
            )
            conn.executemany(
                """
                INSERT INTO nova_rag2_embeddings
                    (user_id, chunk_id, document_name, model_name, embedding_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        return len(records)

    def ensure_indexed(self, user_id: str, chunks: Sequence[dict[str, Any]]) -> int:
        """Backfill legacy lexical chunks and refresh vectors when the model changes."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for chunk in chunks:
            grouped.setdefault(str(chunk["document_name"]), []).append(chunk)
        expected_model = str(
            getattr(self.embedder, "model_name", self.embedder.__class__.__name__)
        )
        indexed_count = 0
        with self._connect() as conn:
            existing_rows = conn.execute(
                "SELECT chunk_id, model_name FROM nova_rag2_embeddings WHERE user_id = ?",
                (user_id,),
            ).fetchall()
        existing = {row["chunk_id"]: row["model_name"] for row in existing_rows}
        for document_name, document_chunks in grouped.items():
            needs_refresh = any(
                existing.get(str(chunk["id"])) != expected_model
                for chunk in document_chunks
            )
            if needs_refresh:
                indexed_count += self.index_chunks(user_id, document_name, document_chunks)
        return indexed_count

    def remove_document(self, user_id: str, document_name: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM nova_rag2_embeddings WHERE user_id = ? AND document_name = ?",
                (user_id, document_name),
            )
            return cursor.rowcount

    def search(
        self,
        user_id: str,
        query: str,
        chunks: Sequence[dict[str, Any]],
        lexical_scores: dict[str, float],
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Rank only caller-owned chunks using reciprocal-rank fusion."""
        if not chunks or top_k <= 0:
            return []
        allowed_ids = {str(chunk["id"]) for chunk in chunks}
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, embedding_json
                FROM nova_rag2_embeddings
                WHERE user_id = ?
                """,
                (user_id,),
            ).fetchall()

        stored = {
            row["chunk_id"]: json.loads(row["embedding_json"])
            for row in rows
            if row["chunk_id"] in allowed_ids
        }
        semantic_scores: dict[str, float] = {}
        if stored:
            query_vector = self.embedder.encode([query])[0]
            for chunk_id, vector in stored.items():
                score = cosine_similarity(query_vector, vector)
                if score > 0.0:
                    semantic_scores[chunk_id] = score

        lexical_order = sorted(
            (key for key, score in lexical_scores.items() if score > 0.0),
            key=lambda key: lexical_scores[key],
            reverse=True,
        )
        semantic_order = sorted(
            semantic_scores, key=lambda key: semantic_scores[key], reverse=True
        )
        lexical_rank = {chunk_id: rank for rank, chunk_id in enumerate(lexical_order, 1)}
        semantic_rank = {chunk_id: rank for rank, chunk_id in enumerate(semantic_order, 1)}

        # RRF is scale-independent, so cosine and lexical scores need not share a range.
        rrf_constant = 60
        ranked: list[dict[str, Any]] = []
        for chunk in chunks:
            chunk_id = str(chunk["id"])
            lex_rank = lexical_rank.get(chunk_id)
            sem_rank = semantic_rank.get(chunk_id)
            if not lex_rank and not sem_rank:
                continue
            fused = (
                (0.45 / (rrf_constant + lex_rank) if lex_rank else 0.0)
                + (0.55 / (rrf_constant + sem_rank) if sem_rank else 0.0)
            )
            ranked.append(
                {
                    **chunk,
                    "lexical_score": round(lexical_scores.get(chunk_id, 0.0), 5),
                    "semantic_score": round(semantic_scores.get(chunk_id, 0.0), 5),
                    "score": round(fused, 6),
                    "retrieval_mode": "hybrid" if sem_rank else "keyword_fallback",
                }
            )
        ranked.sort(key=lambda item: item["score"], reverse=True)

        # Optional cross-encoder reranking is disabled unless explicitly configured.
        reranker_name = os.getenv("NOVA_RAG2_RERANKER_MODEL", "").strip()
        if reranker_name and ranked:
            try:
                if not self._reranker_loaded:
                    from sentence_transformers import CrossEncoder
                    self._reranker = CrossEncoder(
                        reranker_name,
                        device=os.getenv("NOVA_RAG2_DEVICE", "cpu"),
                    )
                    self._reranker_loaded = True
                candidate_pool = ranked[: max(top_k * 5, top_k)]
                pairs = [(query, item["content"]) for item in candidate_pool]
                scores = self._reranker.predict(pairs)
                for item, score in zip(candidate_pool, scores):
                    item["reranker_score"] = float(score)
                candidate_pool.sort(
                    key=lambda item: item.get("reranker_score", float("-inf")),
                    reverse=True,
                )
                return candidate_pool[:top_k]
            except Exception as exc:
                raise RuntimeError(
                    "RAG 2.0 cross-encoder reranking could not be initialized or executed."
                ) from exc
        return ranked[:top_k]
