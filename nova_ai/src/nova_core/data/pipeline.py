"""Data ingestion, quality filtering, deduplication, and sharded batching pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Iterable

from nova_core.tokenizer.bpe import ByteLevelBPETokenizer


def sha256_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """Tokenized training and validation token streams."""

    train_tokens: list[int]
    val_tokens: list[int]
    total_documents: int
    kept_documents: int
    deduplicated_count: int
    vocab_size: int


class TextDatasetPipeline:
    """Cleans, deduplicates, splits, and tokenizes corpora without train/val leakage."""

    def __init__(self, min_chars: int = 16, val_ratio: float = 0.15, seed: int = 42) -> None:
        if not (0.0 < val_ratio < 0.5):
            raise ValueError("val_ratio must be strictly inside (0, 0.5).")
        self.min_chars = min_chars
        self.val_ratio = val_ratio
        self.seed = seed

    def filter_and_deduplicate(self, raw_texts: Iterable[str]) -> tuple[list[str], int, int]:
        seen_hashes: set[str] = set()
        kept: list[str] = []
        total = 0
        deduped = 0

        for text in raw_texts:
            total += 1
            cleaned = text.strip()
            if len(cleaned) < self.min_chars:
                continue
            digest = sha256_hash(cleaned)
            if digest in seen_hashes:
                deduped += 1
                continue
            seen_hashes.add(digest)
            kept.append(cleaned)

        return kept, total, deduped

    def prepare(
        self,
        raw_texts: Iterable[str],
        tokenizer: ByteLevelBPETokenizer,
    ) -> DatasetSplit:
        docs, total, deduped = self.filter_and_deduplicate(raw_texts)
        if not docs:
            raise ValueError("No valid documents remained after quality filtering.")

        rng = random.Random(self.seed)
        shuffled = list(docs)
        rng.shuffle(shuffled)

        if len(shuffled) == 1:
            train_docs = shuffled
            val_docs = shuffled
        else:
            val_count = max(1, int(round(len(shuffled) * self.val_ratio)))
            val_docs = shuffled[:val_count]
            train_docs = shuffled[val_count:]

        train_tokens: list[int] = []
        for doc in train_docs:
            train_tokens.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))

        val_tokens: list[int] = []
        for doc in val_docs:
            val_tokens.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))

        return DatasetSplit(
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            total_documents=total,
            kept_documents=len(docs),
            deduplicated_count=deduped,
            vocab_size=tokenizer.vocab_size,
        )

    @staticmethod
    def sample_batch(
        tokens: list[int],
        batch_size: int,
        seq_len: int,
        rng: random.Random,
    ) -> tuple[list[list[int]], list[list[int]]]:
        """Sample (inputs, targets) windows of length seq_len."""
        if len(tokens) < 2:
            raise ValueError("Token stream too short to form input/target pairs.")

        effective_len = min(seq_len, len(tokens) - 1)
        max_start = len(tokens) - effective_len - 1
        x_batch: list[list[int]] = []
        y_batch: list[list[int]] = []
        for _ in range(batch_size):
            start = rng.randint(0, max_start) if max_start > 0 else 0
            x_batch.append(tokens[start : start + effective_len])
            y_batch.append(tokens[start + 1 : start + 1 + effective_len])
        return x_batch, y_batch
