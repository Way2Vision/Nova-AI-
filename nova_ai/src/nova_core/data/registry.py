"""Real-world dataset ingestion, license verification, PII scrubbing, deduplication, splitting, and versioning."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from nova_core.data.pipeline import sha256_hash
from nova_core.data.starter_corpus import DATASET_CORPORA, STARTER_DATASETS, export_datasets_to_disk
from nova_core.db.store import NovaStore
from nova_core.tools.registry import safe_urlopen

ALLOWED_REMOTE_DOMAINS = (
    "datasets-server.huggingface.co",
    "huggingface.co",
    "hf.co",
    "githubusercontent.com",
    "raw.githubusercontent.com",
    "dumps.wikimedia.org",
    "en.wikipedia.org",
)

ALLOWED_OPEN_LICENSES = (
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc0-1.0",
    "public-domain",
    "user-owned",
)

_LICENSE_ALIASES = {
    "apache license 2.0": "apache-2.0",
    "apache 2.0": "apache-2.0",
    "mit license": "mit",
    "bsd 3-clause": "bsd-3-clause",
    "bsd 2-clause": "bsd-2-clause",
    "creative commons attribution 4.0": "cc-by-4.0",
    "cc by 4.0": "cc-by-4.0",
    "creative commons attribution sharealike 4.0": "cc-by-sa-4.0",
    "cc by-sa 4.0": "cc-by-sa-4.0",
    "cc0": "cc0-1.0",
    "public domain": "public-domain",
    "user owned": "user-owned",
}


def normalize_training_license(value: str) -> str:
    """Accept only exact known license identifiers or explicit common aliases."""
    normalized = re.sub(r"\s+", " ", str(value).strip().lower().replace("_", "-"))
    canonical = _LICENSE_ALIASES.get(normalized, normalized)
    if canonical not in ALLOWED_OPEN_LICENSES:
        raise ValueError(
            f"License '{value}' is not an accepted training license identifier. "
            f"Choose one of: {', '.join(ALLOWED_OPEN_LICENSES)}. "
            "The uploader remains responsible for confirming the source's actual terms."
        )
    return canonical

_PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9\-_]{16,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"), "[REDACTED_PHONE]"),
]


def _utc_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def scrub_sensitive_info(text: str) -> tuple[str, int]:
    """Redact API keys, tokens, emails, and phone numbers prior to dataset storage."""
    redactions = 0
    cleaned = text
    for pat, repl in _PII_PATTERNS:
        cleaned, cnt = pat.subn(repl, cleaned)
        redactions += cnt
    return cleaned, redactions


def detect_language_tag(texts: list[str]) -> str:
    sample = " ".join(texts[:20])
    has_telugu = any("\u0c00" <= ch <= "\u0c7f" for ch in sample)
    has_hindi = any("\u0900" <= ch <= "\u097f" for ch in sample)
    has_japanese = any("\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9faf" for ch in sample)
    has_arabic = any("\u0600" <= ch <= "\u06ff" for ch in sample)
    langs: list[str] = []
    if any("a" <= ch.lower() <= "z" for ch in sample):
        langs.append("en")
    if has_telugu:
        langs.append("te")
    if has_hindi:
        langs.append("hi")
    if has_japanese:
        langs.append("ja")
    if has_arabic:
        langs.append("ar")
    return "+".join(langs) if langs else "en"


def _compute_split_counts(n: int) -> dict[str, int]:
    if n <= 0:
        return {"train": 0, "val": 0, "test": 0}
    if n == 1:
        return {"train": 1, "val": 0, "test": 0}
    if n == 2:
        return {"train": 1, "val": 1, "test": 0}
    val_n = max(1, int(round(n * 0.1)))
    test_n = max(1, int(round(n * 0.1)))
    train_n = max(1, n - val_n - test_n)
    return {"train": train_n, "val": val_n, "test": test_n}


class DatasetRegistry:
    """Manages licensed training datasets, cleaning, deduplication, ingestion, and versioning."""

    def __init__(self, repo_root: str | Path, store: NovaStore) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.store = store
        self.custom_dir = self.repo_root / "datasets" / "custom"
        self.custom_dir.mkdir(parents=True, exist_ok=True)

    def sync_builtin_catalog(self) -> list[dict[str, Any]]:
        export_datasets_to_disk(self.repo_root)
        records: list[dict[str, Any]] = []
        for ds_id, meta in STARTER_DATASETS.items():
            texts = DATASET_CORPORA[ds_id]
            fp = self.repo_root / meta["file"]
            size_bytes = fp.stat().st_size if fp.exists() else sum(len(t.encode("utf-8")) for t in texts)
            digest = hashlib.sha256("".join(texts[:5]).encode("utf-8")).hexdigest()[:8]
            lang = detect_language_tag(texts)
            rec = self.store.upsert_dataset_record(
                {
                    "id": ds_id,
                    "name": meta["name"],
                    "source": "NOVA Project Authored Corpus",
                    "download_url": "local://datasets/" + Path(meta["file"]).name,
                    "license": meta["license"],
                    "collection_date": "2026-11-29",
                    "language": lang,
                    "size_bytes": size_bytes,
                    "record_count": len(texts),
                    "dedup_count": 0,
                    "pii_redacted_count": 0,
                    "split_counts": _compute_split_counts(len(texts)),
                    "processing_status": "validated",
                    "training_eligible": True,
                    "version": f"v1-{digest}",
                    "file_path": str(fp),
                }
            )
            records.append(rec)
        return records

    def list_datasets(self) -> list[dict[str, Any]]:
        existing = self.store.list_dataset_records()
        existing_ids = {r["id"] for r in existing}
        if not set(STARTER_DATASETS.keys()).issubset(existing_ids):
            self.sync_builtin_catalog()
            existing = self.store.list_dataset_records()
        return existing

    def _clean_and_prepare_records(self, raw_items: list[str]) -> tuple[list[str], int, int]:
        seen: set[str] = set()
        kept: list[str] = []
        deduped = 0
        pii_total = 0
        for raw in raw_items:
            text = " ".join(raw.splitlines()).strip() if "\n" not in raw else raw.strip()
            if len(text) < 12:
                continue
            scrubbed, redacted = scrub_sensitive_info(text)
            pii_total += redacted
            digest = sha256_hash(scrubbed)
            if digest in seen:
                deduped += 1
                continue
            seen.add(digest)
            kept.append(scrubbed)
        return kept, deduped, pii_total

    def ingest_texts(
        self,
        *,
        dataset_id: str,
        name: str,
        raw_texts: list[str],
        source: str,
        license_name: str,
        download_url: str = "",
        user_id: str | None = None,
        training_eligible: bool = True,
    ) -> dict[str, Any]:
        safe_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", dataset_id.strip().lower()).strip("_")
        if not safe_id:
            raise ValueError("Dataset ID must contain alphanumeric characters.")
        if safe_id in STARTER_DATASETS:
            raise ValueError(f"Cannot overwrite built-in dataset '{safe_id}'. Use a new dataset ID.")
        existing = self.store.get_dataset_record(safe_id)
        if existing and existing.get("created_by") != user_id:
            raise ValueError("A custom dataset ID is already owned by another account and cannot be overwritten.")

        canonical_license = normalize_training_license(license_name)

        cleaned, deduped, pii_count = self._clean_and_prepare_records(raw_texts)
        if not cleaned:
            raise ValueError("No valid records (>= 12 chars) remained after cleaning and deduplication.")

        target = self.custom_dir / f"{safe_id}.jsonl"
        lines = [
            json.dumps({"id": f"{safe_id}_{i+1:04d}", "text": doc}, ensure_ascii=False)
            for i, doc in enumerate(cleaned)
        ]
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:8]

        rec = self.store.upsert_dataset_record(
            {
                "id": safe_id,
                "name": name.strip() or safe_id,
                "source": source.strip() or "User Uploaded Corpus",
                "download_url": download_url.strip(),
                "license": canonical_license,
                "collection_date": _utc_date(),
                "language": detect_language_tag(cleaned),
                "size_bytes": target.stat().st_size,
                "record_count": len(cleaned),
                "dedup_count": deduped,
                "pii_redacted_count": pii_count,
                "split_counts": _compute_split_counts(len(cleaned)),
                "processing_status": "validated",
                "training_eligible": training_eligible,
                "version": f"v1-{digest}",
                "file_path": str(target),
                "created_by": user_id,
            }
        )
        if user_id:
            self.store.log_audit(user_id, "dataset:ingest", safe_id, "ok", {"records": len(cleaned), "license": canonical_license})
        return rec

    def ingest_from_permitted_url(
        self,
        *,
        dataset_id: str,
        name: str,
        url: str,
        license_name: str,
        user_id: str | None = None,
        max_records: int = 200,
    ) -> dict[str, Any]:
        """Download JSON/JSONL/TXT dataset rows from allowlisted open dataset hosts."""
        max_records = min(max(1, int(max_records)), 5000)
        parsed = urllib_parse.urlparse(url.strip())
        if parsed.scheme != "https":
            raise ValueError("Only https:// URLs from allowlisted open-data repositories are permitted.")
        host = (parsed.hostname or "").lower()
        if not any(host == dom or host.endswith("." + dom) for dom in ALLOWED_REMOTE_DOMAINS):
            raise ValueError(
                f"Host '{host}' is not on the permitted open dataset repository allowlist: {', '.join(ALLOWED_REMOTE_DOMAINS)}"
            )

        req = urllib_request.Request(url.strip(), headers={"User-Agent": "NOVA-AI-DatasetIngest/1.0"})
        with safe_urlopen(req, timeout=15, allowed_hosts=ALLOWED_REMOTE_DOMAINS) as resp:
            raw_bytes = resp.read(2_000_000)
        text = raw_bytes.decode("utf-8", errors="replace")

        raw_docs: list[str] = []
        stripped = text.lstrip()
        if stripped.startswith("{") and "rows" in stripped[:300]:
            # Hugging Face Datasets Server JSON format
            obj = json.loads(text)
            for entry in obj.get("rows", [])[:max_records]:
                row = entry.get("row", entry) if isinstance(entry, dict) else {}
                if isinstance(row, dict):
                    if "instruction" in row and "output" in row:
                        inp = f"\n{row['input']}" if row.get("input") else ""
                        raw_docs.append(f"<|user|>{row['instruction']}{inp}<|eos|><|assistant|>{row['output']}<|eos|>")
                    elif "question" in row and "answer" in row:
                        raw_docs.append(f"<|user|>{row['question']}<|eos|><|assistant|>{row['answer']}<|eos|>")
                    elif "text" in row:
                        raw_docs.append(str(row["text"]))
                    else:
                        raw_docs.append(" ".join(f"{k}: {v}" for k, v in row.items() if v))
        else:
            for line in text.splitlines()[:max_records]:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            if "text" in obj:
                                raw_docs.append(str(obj["text"]))
                            elif "question" in obj and "answer" in obj:
                                raw_docs.append(f"<|user|>{obj['question']}<|eos|><|assistant|>{obj['answer']}<|eos|>")
                            continue
                    except Exception:
                        pass
                raw_docs.append(line)

        return self.ingest_texts(
            dataset_id=dataset_id,
            name=name,
            raw_texts=raw_docs,
            source=f"Remote Open Repository ({host})",
            license_name=license_name,
            download_url=url.strip(),
            user_id=user_id,
            training_eligible=True,
        )

    def preview_dataset(self, dataset_id: str, limit: int = 12) -> dict[str, Any]:
        rec = self.store.get_dataset_record(dataset_id)
        if not rec:
            self.sync_builtin_catalog()
            rec = self.store.get_dataset_record(dataset_id)
        if not rec:
            raise ValueError(f"Dataset '{dataset_id}' not found.")
        samples: list[str] = []
        fp = Path(rec["file_path"]) if rec.get("file_path") else None
        if fp and fp.exists():
            for line in fp.read_text(encoding="utf-8", errors="replace").splitlines()[:limit]:
                if line.strip():
                    try:
                        obj = json.loads(line)
                        samples.append(str(obj.get("text", line)))
                    except Exception:
                        samples.append(line)
        elif dataset_id in DATASET_CORPORA:
            samples = DATASET_CORPORA[dataset_id][:limit]
        return {"dataset": rec, "samples": samples}

    def delete_custom_dataset(
        self,
        dataset_id: str,
        user_id: str | None = None,
        role: str = "user",
    ) -> bool:
        if dataset_id in STARTER_DATASETS:
            raise ValueError("Built-in curriculum datasets cannot be deleted.")
        record = self.store.get_dataset_record(dataset_id)
        if not record:
            return False
        owner_id = record.get("created_by")
        if owner_id and owner_id != user_id and role != "admin":
            raise ValueError("Only the dataset owner or an administrator may delete this dataset.")
        if not owner_id and role != "admin":
            raise ValueError("Only an administrator may delete a system-owned custom dataset.")
        target = self.custom_dir / f"{dataset_id}.jsonl"
        if target.exists():
            target.unlink()
        ok = self.store.delete_dataset_record(dataset_id)
        if user_id and ok:
            self.store.log_audit(user_id, "dataset:delete", dataset_id, "ok", {})
        return ok
