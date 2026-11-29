"""From-scratch Byte-Level BPE Tokenizer with NFKC normalization and lossless UTF-8 encoding."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool_call|>",
    "<|tool_result|>",
)

PRETOKENIZE_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


class ByteLevelBPETokenizer:
    """Self-contained Byte-Level Byte Pair Encoding tokenizer.

    Base vocabulary consists of the 256 raw byte values (0..255), followed by
    special control tokens, followed by learned BPE merge tokens. Because every
    UTF-8 byte has an entry in the base vocabulary, encoding is 100% lossless
    for arbitrary text, source code, math notation, and multilingual strings.
    """

    def __init__(
        self,
        merges: list[tuple[int, int]] | None = None,
        special_tokens: tuple[str, ...] = SPECIAL_TOKENS,
    ) -> None:
        self.special_tokens = tuple(special_tokens)
        self.merges: list[tuple[int, int]] = list(merges or [])
        self._build_vocab()

    def _build_vocab(self) -> None:
        self.id_to_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}

        next_id = 256
        for tok in self.special_tokens:
            self.special_to_id[tok] = next_id
            self.id_to_special[next_id] = tok
            self.id_to_bytes[next_id] = tok.encode("utf-8")
            next_id += 1

        self.merge_ranks: dict[tuple[int, int], int] = {}
        self.merge_to_id: dict[tuple[int, int], int] = {}
        for rank, pair in enumerate(self.merges):
            a, b = pair
            self.merge_ranks[pair] = rank
            self.merge_to_id[pair] = next_id
            self.id_to_bytes[next_id] = self.id_to_bytes[a] + self.id_to_bytes[b]
            next_id += 1

        self.vocab_size = next_id
        self.pad_id = self.special_to_id["<|pad|>"]
        self.bos_id = self.special_to_id["<|bos|>"]
        self.eos_id = self.special_to_id["<|eos|>"]
        self.unk_id = self.special_to_id["<|unk|>"]

        escaped = "|".join(re.escape(tok) for tok in self.special_tokens)
        self._special_split_re = re.compile(f"({escaped})") if escaped else None

    @staticmethod
    def normalize(text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    @classmethod
    def train_from_texts(
        cls,
        texts: list[str],
        vocab_size: int = 1024,
        min_frequency: int = 2,
        special_tokens: tuple[str, ...] = SPECIAL_TOKENS,
    ) -> "ByteLevelBPETokenizer":
        """Learn BPE merge rules directly from raw training texts."""
        base_size = 256 + len(special_tokens)
        if vocab_size < base_size:
            raise ValueError(
                f"vocab_size ({vocab_size}) must be >= {base_size} (256 bytes + {len(special_tokens)} special tokens)."
            )

        num_merges = vocab_size - base_size
        word_freqs: Counter[tuple[int, ...]] = Counter()
        for raw_text in texts:
            norm_text = cls.normalize(raw_text)
            for chunk in PRETOKENIZE_PATTERN.findall(norm_text):
                byte_ids = tuple(chunk.encode("utf-8"))
                if byte_ids:
                    word_freqs[byte_ids] += 1

        merges: list[tuple[int, int]] = []
        next_id = base_size

        for _ in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for token_seq, freq in word_freqs.items():
                if len(token_seq) < 2:
                    continue
                for i in range(len(token_seq) - 1):
                    pair_counts[(token_seq[i], token_seq[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < min_frequency:
                break

            merges.append(best_pair)
            new_word_freqs: Counter[tuple[int, ...]] = Counter()
            a, b = best_pair
            for token_seq, freq in word_freqs.items():
                if len(token_seq) < 2:
                    new_word_freqs[token_seq] += freq
                    continue
                merged: list[int] = []
                i = 0
                n = len(token_seq)
                while i < n:
                    if i < n - 1 and token_seq[i] == a and token_seq[i + 1] == b:
                        merged.append(next_id)
                        i += 2
                    else:
                        merged.append(token_seq[i])
                        i += 1
                new_word_freqs[tuple(merged)] += freq
            word_freqs = new_word_freqs
            next_id += 1

        return cls(merges=merges, special_tokens=special_tokens)

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        if len(ids) < 2 or not self.merge_ranks:
            return ids

        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = len(self.merges) + 1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_id = self.merge_to_id[best_pair]
            merged: list[int] = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged
        return ids

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
        pad_to_length: int | None = None,
    ) -> list[int]:
        """Encode text into token IDs, preserving special tokens verbatim."""
        ids: list[int] = [self.bos_id] if add_bos else []

        segments = self._special_split_re.split(text) if self._special_split_re else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self.special_to_id:
                ids.append(self.special_to_id[seg])
            else:
                norm_seg = self.normalize(seg)
                for chunk in PRETOKENIZE_PATTERN.findall(norm_seg):
                    ids.extend(self._encode_chunk(chunk))

        if add_eos:
            ids.append(self.eos_id)
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
        if pad_to_length is not None and len(ids) < pad_to_length:
            ids.extend([self.pad_id] * (pad_to_length - len(ids)))
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to UTF-8 text."""
        out_bytes = bytearray()
        for tid in token_ids:
            if tid in self.id_to_special:
                if not skip_special_tokens:
                    out_bytes.extend(self.id_to_special[tid].encode("utf-8"))
                continue
            chunk = self.id_to_bytes.get(tid)
            if chunk is not None:
                out_bytes.extend(chunk)
        return out_bytes.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "nova-bpe-v1",
            "special_tokens": list(self.special_tokens),
            "merges": [list(pair) for pair in self.merges],
            "vocab_size": self.vocab_size,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "ByteLevelBPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data["merges"]]
        specials = tuple(data["special_tokens"])
        return cls(merges=merges, special_tokens=specials)
