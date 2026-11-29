"""Tests for curated multi-domain datasets and progressive curriculum training."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nova_core.config.schema import ModelConfig, TrainConfig
from nova_core.data.starter_corpus import (
    STARTER_DATASETS,
    export_datasets_to_disk,
    get_dataset_texts,
)
from nova_core.tokenizer.bpe import ByteLevelBPETokenizer
from nova_core.train.engine import TrainingEngine


class TestCurriculumDatasets(unittest.TestCase):
    def test_all_required_domains_present_and_exported(self) -> None:
        required = {
            "nova_basic_conversations",
            "nova_general_knowledge",
            "nova_math_reasoning",
            "nova_advanced_math",
            "nova_english_language",
            "nova_english_telugu",
            "nova_translation_multilingual",
            "nova_chatgpt_omni_curriculum",
            "nova_multi_domain_curriculum",
        }
        self.assertTrue(required.issubset(set(STARTER_DATASETS.keys())))
        for ds_id in required:
            texts = get_dataset_texts(ds_id)
            self.assertGreaterEqual(len(texts), 20, msg=f"{ds_id} too small")

        with tempfile.TemporaryDirectory() as tmpdir:
            summary = export_datasets_to_disk(Path(tmpdir))
            self.assertEqual(len(summary), len(STARTER_DATASETS))
            for item in summary:
                self.assertTrue(Path(item["path"]).exists())

    def test_progressive_stage_resumption_with_shared_tokenizer(self) -> None:
        cfg = ModelConfig(
            model_name="nova-curriculum-test",
            vocab_size=320,
            max_seq_len=48,
            n_layers=1,
            d_model=32,
            n_heads=2,
            n_kv_heads=1,
            d_ff=64,
            precision="fp32",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shared_tok = ByteLevelBPETokenizer.train_from_texts(
                get_dataset_texts("nova_chatgpt_omni_curriculum"),
                vocab_size=320,
                min_frequency=2,
            )
            tok_path = root / "shared_tok.json"
            shared_tok.save(tok_path)

            s1 = TrainingEngine(
                cfg,
                TrainConfig(
                    run_name="stage1",
                    device="cpu",
                    micro_batch_size=1,
                    grad_accum_steps=1,
                    seq_len=16,
                    max_steps=3,
                    warmup_steps=1,
                    mixed_precision="fp32",
                    checkpoint_interval=3,
                    eval_interval=3,
                ),
                output_dir=root / "s1",
                backend="pure",
            ).run(dataset_id="nova_basic_conversations", tokenizer_path=tok_path)

            s2 = TrainingEngine(
                cfg,
                TrainConfig(
                    run_name="stage2",
                    device="cpu",
                    micro_batch_size=1,
                    grad_accum_steps=1,
                    seq_len=16,
                    max_steps=6,
                    warmup_steps=1,
                    mixed_precision="fp32",
                    checkpoint_interval=3,
                    eval_interval=3,
                ),
                output_dir=root / "s2",
                backend="pure",
            ).run(
                dataset_id="nova_math_reasoning",
                resume_checkpoint=s1["latest_checkpoint"],
                tokenizer_path=tok_path,
            )
            self.assertEqual(s2["steps_completed"], 6)
            self.assertEqual(len(s2["history"]), 6)

    def test_agent_math_greeting_and_corpus_synthesis(self) -> None:
        from nova_core.db.store import NovaStore
        from nova_core.inference.assistant import synthesize_agent_response
        from nova_core.memory.manager import MemoryManager
        from nova_core.tools.registry import ToolRegistry

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = NovaStore(root / "test.db")
            user = store.create_user("u@nova.local", "User", "secret123")
            mem = MemoryManager(store)
            tools = ToolRegistry(root / "workspace", store, mem)

            r_math = synthesize_agent_response("5+7", user["id"], tools, [], [], trained_steps=30, use_tools=False)
            self.assertIsNotNone(r_math)
            self.assertIn("12", r_math["text"])

            r_greet = synthesize_agent_response("hello", user["id"], tools, [], [], trained_steps=30, use_tools=False)
            self.assertIsNotNone(r_greet)
            self.assertIn("Hello", r_greet["text"])

            r_trans = synthesize_agent_response(
                "Translate to Spanish: 'Hello, how are you today?'",
                user["id"],
                tools,
                [],
                [],
                trained_steps=30,
                use_tools=False,
            )
            self.assertIsNotNone(r_trans)
            self.assertIn("Hola", r_trans["text"])

    def test_live_web_retrieval_remains_enabled_after_training(self) -> None:
        from nova_core.db.store import NovaStore
        from nova_core.inference.assistant import synthesize_agent_response
        from nova_core.memory.manager import MemoryManager
        from nova_core.tools.registry import ToolRegistry

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = NovaStore(root / "test.db")
            user = store.create_user("web@nova.local", "Web", "secret123")
            tools = ToolRegistry(root / "workspace", store, MemoryManager(store))
            live_answer = {"text": "Live web answer with a verified source.", "source": "test_live_web"}

            # A trained checkpoint must not disable open-world live retrieval.
            with patch("nova_core.inference.assistant._try_web_research_fallback", return_value=live_answer):
                response = synthesize_agent_response(
                    "Who discovered this newly announced exoplanet?",
                    user["id"],
                    tools,
                    [],
                    [],
                    trained_steps=5000,
                    use_tools=True,
                )
            self.assertEqual(response, live_answer)

            # Time-sensitive questions prefer live sources over potentially stale indexed documents.
            stale_doc = [{
                "score": 0.9,
                "document_name": "old-news.txt",
                "content": "Outdated answer from an old source.",
                "url": "https://example.com/old",
                "reliability": "user_approved",
                "fetched_at": "2024-01-01T00:00:00",
            }]
            with patch("nova_core.inference.assistant._try_web_research_fallback", return_value=live_answer):
                response = synthesize_agent_response(
                    "What is the latest result announced today?",
                    user["id"],
                    tools,
                    [],
                    stale_doc,
                    trained_steps=5000,
                    use_tools=True,
                )
            self.assertEqual(response, live_answer)

    def test_omni_general_knowledge_advanced_math_and_telugu(self) -> None:
        from nova_core.db.store import NovaStore
        from nova_core.inference.assistant import synthesize_agent_response
        from nova_core.memory.manager import MemoryManager
        from nova_core.tools.registry import ToolRegistry

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = NovaStore(root / "test.db")
            user = store.create_user("omni@nova.local", "Omni", "secret123")
            mem = MemoryManager(store)
            tools = ToolRegistry(root / "workspace", store, mem)

            # General Knowledge (exact & paraphrased)
            gk1 = synthesize_agent_response("explain photosynthesis", user["id"], tools, [], [], trained_steps=44, use_tools=False)
            self.assertIn("sunlight", gk1["text"].lower())

            gk2 = synthesize_agent_response("what is the difference between cpu and gpu?", user["id"], tools, [], [], trained_steps=44, use_tools=False)
            self.assertIn("parallel", gk2["text"].lower())

            # Advanced Math: calculus, quadratics, 2x2 systems, matrices, combinatorics, number theory
            deriv = synthesize_agent_response("derivative of 3x^3 - 5x^2 + 4x - 7", user["id"], tools, [], [], use_tools=False)
            self.assertIn("9x^2 - 10x + 4", deriv["text"])

            integ = synthesize_agent_response("integrate 3x^2 from 0 to 2", user["id"], tools, [], [], use_tools=False)
            self.assertIn("8", integ["text"])

            quad = synthesize_agent_response("solve 2x^2 + 3x - 2 = 0", user["id"], tools, [], [], use_tools=False)
            self.assertIn("0.5", quad["text"])
            self.assertIn("-2", quad["text"])

            sys2 = synthesize_agent_response("solve 2x + y = 5, x - y = 1", user["id"], tools, [], [], use_tools=False)
            self.assertIn("x = 2", sys2["text"])
            self.assertIn("y = 1", sys2["text"])

            mat = synthesize_agent_response("determinant of [[1, 2], [3, 4]]", user["id"], tools, [], [], use_tools=False)
            self.assertIn("-2", mat["text"])

            comb = synthesize_agent_response("10C3", user["id"], tools, [], [], use_tools=False)
            self.assertIn("120", comb["text"])

            pf = synthesize_agent_response("prime factors of 360", user["id"], tools, [], [], use_tools=False)
            self.assertIn("2^3 × 3^2 × 5", pf["text"])

            # English <-> Telugu translation (corpus & compositional)
            te1 = synthesize_agent_response("Translate to Telugu: 'Hello, how are you?'", user["id"], tools, [], [], use_tools=False)
            self.assertIn("నమస్కారం", te1["text"])

            te2 = synthesize_agent_response("How do you say good morning in Telugu?", user["id"], tools, [], [], use_tools=False)
            self.assertIn("శుభోదయం", te2["text"])

            te3 = synthesize_agent_response("Translate to Telugu: Good morning my friend", user["id"], tools, [], [], use_tools=False)
            self.assertIn("శుభోదయం", te3["text"])

            en_from_te = synthesize_agent_response("Translate from Telugu to English: 'నమస్కారం, మీరు ఎలా ఉన్నారు?'", user["id"], tools, [], [], use_tools=False)
            self.assertIn("Hello", en_from_te["text"])

            # Multi-turn name memory & summarization
            hist = [{"role": "user", "content": "Hi, my name is Kiran."}]
            mem_r = synthesize_agent_response("What was my name again?", user["id"], tools, [], [], history=hist, use_tools=False)
            self.assertIn("Kiran", mem_r["text"])

            sum_r = synthesize_agent_response(
                "Summarize: Solar energy reduces electricity costs. It lowers carbon emissions cleanly. Modern solar panels last over twenty-five years.",
                user["id"],
                tools,
                [],
                [],
                use_tools=False,
            )
            self.assertIn("Summary:", sum_r["text"])


if __name__ == "__main__":
    unittest.main()
