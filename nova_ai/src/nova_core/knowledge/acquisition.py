"""Real-time internet knowledge acquisition, freshness tracking, prompt-injection defense, and cited RAG indexing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
from html.parser import HTMLParser
import re
from typing import Any
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from nova_core.db.store import NovaStore
from nova_core.memory.manager import MemoryManager
from nova_core.tools.registry import _HTMLTextExtractor, _validate_public_http_url, safe_urlopen

TRUSTED_HIGH_DOMAINS = (
    ".gov",
    ".edu",
    "docs.python.org",
    "developer.mozilla.org",
    "pytorch.org",
    "arxiv.org",
    "wikipedia.org",
    "wikimedia.org",
    "nasa.gov",
    "nih.gov",
)

_INJECTION_PATTERNS = (
    re.compile(r"<\|(?:system|user|assistant|eos|bos|pad)\|>"),
    re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions\b"),
    re.compile(r"(?i)\boverride\s+system\s+prompt\b"),
)


def classify_domain_reliability(domain: str) -> str:
    d = domain.lower().strip()
    if any(d.endswith(sfx) or d == sfx.lstrip(".") for sfx in TRUSTED_HIGH_DOMAINS):
        return "trusted_high"
    return "user_approved"


def sanitize_untrusted_text(raw: str) -> str:
    """Strip chat-template special tokens and prompt-injection imperatives from untrusted web/doc content."""
    cleaned = raw
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[FILTERED_DIRECTIVE]", cleaned)
    return " ".join(cleaned.split()).strip()


def extract_publication_date(raw_html: str) -> str:
    patterns = (
        r'<meta[^>]+(?:property|name)=["\'](?:article:published_time|date|pubdate|DC\.date\.issued)["\'][^>]+content=["\']([^"\']+)["\']',
        r'<time[^>]+datetime=["\']([^"\']+)["\']',
    )
    for pat in patterns:
        m = re.search(pat, raw_html, re.IGNORECASE)
        if m:
            return m.group(1).strip()[:32]
    return ""


class KnowledgeAcquisitionEngine:
    """Fetches, validates, deduplicates, tracks freshness, and indexes trusted web knowledge separately from weights."""

    def __init__(self, store: NovaStore, memory: MemoryManager) -> None:
        self.store = store
        self.memory = memory

    def ingest_url(
        self,
        *,
        user_id: str,
        url: str,
        document_name: str | None = None,
        refresh_interval_hours: int = 24,
        raw_html_override: str | None = None,
    ) -> dict[str, Any]:
        """Fetch public URL safely, extract text & publication date, defend against injection, and index with citation."""
        safe_url = _validate_public_http_url(url) if raw_html_override is None else url.strip()
        parsed = urllib_parse.urlparse(safe_url)
        domain = (parsed.hostname or "web").lower()
        reliability = classify_domain_reliability(domain)

        if raw_html_override is not None:
            raw_html = raw_html_override
        else:
            req = urllib_request.Request(
                safe_url,
                headers={"User-Agent": "NOVA-AI-KnowledgeBot/1.0"},
            )
            with safe_urlopen(req, timeout=10) as resp:
                raw_html = resp.read(350_000).decode("utf-8", errors="replace")

        parser = _HTMLTextExtractor()
        parser.feed(raw_html)
        pub_date = extract_publication_date(raw_html)
        title = sanitize_untrusted_text(parser.title or parsed.path.strip("/") or domain)[:140]
        extracted = sanitize_untrusted_text(" ".join(parser.texts))
        if len(extracted) < 20:
            raise ValueError("Extracted webpage text is empty or too short to index.")

        doc_key = (document_name or f"web:{domain}:{title[:48]}").strip()
        content_hash = hashlib.sha256(extracted.encode("utf-8")).hexdigest()

        existing_sources = {
            s["document_name"]: s for s in self.store.list_knowledge_sources(user_id)
        }
        prev = existing_sources.get(doc_key)
        if prev and prev.get("content_hash") == content_hash:
            # Refresh timestamp without duplicating unchanged chunks
            updated_src = self.store.upsert_knowledge_source(
                {
                    **prev,
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                    "refresh_interval_hours": refresh_interval_hours,
                }
            )
            return {
                "status": "unchanged_refreshed",
                "document_name": doc_key,
                "source": updated_src,
                "chunks_indexed": prev.get("chunk_count", 0),
            }

        idx_res = self.memory.index_document(
            user_id=user_id,
            document_name=doc_key,
            content=extracted[:25000],
            url=safe_url,
            domain=domain,
            title=title,
            reliability=reliability,
            published_at=pub_date,
            refresh_interval_hours=refresh_interval_hours,
        )
        self.store.log_audit(
            user_id,
            "knowledge:ingest_url",
            safe_url,
            "ok",
            {"reliability": reliability, "chunks": idx_res["chunks_indexed"]},
        )
        sources = {s["document_name"]: s for s in self.store.list_knowledge_sources(user_id)}
        return {
            "status": "indexed",
            "document_name": doc_key,
            "source": sources.get(doc_key),
            "chunks_indexed": idx_res["chunks_indexed"],
        }

    def refresh_due_sources(self, user_id: str) -> dict[str, Any]:
        """Refresh web knowledge sources whose freshness interval has elapsed."""
        now = datetime.now(timezone.utc)
        sources = self.store.list_knowledge_sources(user_id)
        refreshed: list[str] = []
        errors: list[dict[str, str]] = []
        for src in sources:
            url = src.get("url") or ""
            if not url.startswith(("http://", "https://")):
                continue
            interval_h = max(1, int(src.get("refresh_interval_hours", 24)))
            try:
                fetched_dt = datetime.fromisoformat(src["fetched_at"])
            except Exception:
                fetched_dt = now - timedelta(hours=interval_h + 1)
            if now - fetched_dt >= timedelta(hours=interval_h):
                try:
                    self.ingest_url(
                        user_id=user_id,
                        url=url,
                        document_name=src["document_name"],
                        refresh_interval_hours=interval_h,
                    )
                    refreshed.append(src["document_name"])
                except Exception as exc:
                    errors.append({"document_name": src["document_name"], "error": str(exc)})
        return {"refreshed": refreshed, "errors": errors, "checked": len(sources)}
