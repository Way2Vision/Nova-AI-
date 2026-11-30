"""Unit tests for the optional NOVA RAG 2.0 semantic index."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nova_core.memory.rag2 import RAG2Index


class FakeEmbedder:
    model_name = "fake-test-v1"

    def encode(self, texts):
        vectors = {
            "resignation letter thirty days": [1.0, 0.0],
            "how do i quit my job": [0.98, 0.02],
            "banana bread recipe": [0.0, 1.0],
        }
        return [vectors[text] for text in texts]


class RAG2IndexTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "nova-test.sqlite"
        self.index = RAG2Index(self.db_path, embedder=FakeEmbedder())

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_semantic_search_finds_paraphrase_without_lexical_overlap(self):
        chunks = [
            {"id": "employment", "document_name": "policy.txt",
             "content": "resignation letter thirty days"},
            {"id": "recipe", "document_name": "food.txt",
             "content": "banana bread recipe"},
        ]
        self.index.index_chunks("user-a", "policy.txt", chunks[:1])
        self.index.index_chunks("user-a", "food.txt", chunks[1:])
        results = self.index.search(
            user_id="user-a",
            query="how do i quit my job",
            chunks=chunks,
            lexical_scores={"employment": 0.0, "recipe": 0.0},
            top_k=2,
        )
        self.assertEqual(results[0]["id"], "employment")
        self.assertEqual(results[0]["retrieval_mode"], "hybrid")
        self.assertGreater(results[0]["semantic_score"], 0.9)

    def test_embeddings_are_isolated_by_user(self):
        chunk = {"id": "same-chunk-id", "document_name": "private.txt",
                 "content": "resignation letter thirty days"}
        self.index.index_chunks("user-a", "private.txt", [chunk])
        results = self.index.search(
            user_id="user-b",
            query="how do i quit my job",
            chunks=[chunk],
            lexical_scores={"same-chunk-id": 0.0},
        )
        self.assertEqual(results, [])

    def test_ensure_indexed_backfills_and_does_not_reembed_current_model(self):
        chunks = [
            {"id": "one", "document_name": "policy.txt",
             "content": "resignation letter thirty days"}
        ]
        self.assertEqual(self.index.ensure_indexed("user-a", chunks), 1)
        self.assertEqual(self.index.ensure_indexed("user-a", chunks), 0)


if __name__ == "__main__":
    unittest.main()
