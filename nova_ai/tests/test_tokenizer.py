"""Tests for NOVA AI Byte-Level BPE Tokenizer."""

from pathlib import Path
import tempfile
import unittest

from nova_core.data.starter_corpus import get_dataset_texts
from nova_core.tokenizer.bpe import ByteLevelBPETokenizer


class TestBPETokenizer(unittest.TestCase):
    def test_train_encode_decode_lossless_roundtrip(self) -> None:
        corpus = get_dataset_texts("nova_core_foundations")
        tok = ByteLevelBPETokenizer.train_from_texts(corpus, vocab_size=420, min_frequency=2)
        self.assertGreater(tok.vocab_size, 265)

        samples = [
            "Hello NOVA AI! Let's compute 3x + 7 = 22.",
            "def solve(n: int) -> list[int]:\n    return [i * i for i in range(n)]",
            "Multilingual UTF-8 check: café, naïve, Zürich, Δx → ∞, 日本語",
        ]
        for text in samples:
            ids = tok.encode(text, add_bos=True, add_eos=True)
            self.assertEqual(ids[0], tok.bos_id)
            self.assertEqual(ids[-1], tok.eos_id)
            decoded = tok.decode(ids, skip_special_tokens=True)
            self.assertEqual(decoded, tok.normalize(text))

    def test_special_tokens_preserved_and_save_load(self) -> None:
        tok = ByteLevelBPETokenizer.train_from_texts(
            ["<|user|>hi<|eos|><|assistant|>hello world<|eos|>"] * 4,
            vocab_size=300,
        )
        encoded = tok.encode("<|user|>hi<|eos|><|assistant|>hello world<|eos|>")
        self.assertIn(tok.special_to_id["<|user|>"], encoded)
        self.assertIn(tok.special_to_id["<|assistant|>"], encoded)
        self.assertEqual(encoded.count(tok.eos_id), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokenizer.json"
            tok.save(path)
            loaded = ByteLevelBPETokenizer.load(path)
            self.assertEqual(loaded.encode("hello world"), tok.encode("hello world"))
            self.assertEqual(loaded.vocab_size, tok.vocab_size)


if __name__ == "__main__":
    unittest.main()
