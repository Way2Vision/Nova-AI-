"""Tests for NOVA AI checkpoint loading and streaming autoregressive inference."""

from pathlib import Path
import tempfile
import unittest

from nova_core.config.schema import ModelConfig, TrainConfig
from nova_core.inference.provider import GenerationParams, load_provider_from_checkpoint
from nova_core.train.engine import TrainingEngine


class TestInferenceEngine(unittest.TestCase):
    def test_load_checkpoint_and_stream_generation(self) -> None:
        cfg = ModelConfig(
            model_name="nova-infer-smoke",
            vocab_size=300,
            max_seq_len=32,
            n_layers=1,
            d_model=32,
            n_heads=2,
            n_kv_heads=1,
            d_ff=48,
            init_std=0.05,
            precision="fp32",
        )
        train_cfg = TrainConfig(
            run_name="infer-smoke",
            seed=42,
            device="cpu",
            micro_batch_size=1,
            grad_accum_steps=1,
            seq_len=16,
            max_steps=4,
            learning_rate=5e-3,
            min_learning_rate=1e-3,
            warmup_steps=1,
            mixed_precision="fp32",
            checkpoint_interval=4,
            eval_interval=4,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = TrainingEngine(cfg, train_cfg, output_dir=tmpdir, backend="pure")
            summary = engine.run(dataset_id="nova_core_foundations")

            provider = load_provider_from_checkpoint(
                summary["latest_checkpoint"],
                summary["tokenizer_path"],
            )
            info = provider.info()
            self.assertEqual(info["provider"], "local_pure")
            self.assertEqual(info["trained_steps"], 4)

            chunks = list(
                provider.stream_completion(
                    "<|user|>What is NOVA AI?<|eos|><|assistant|>",
                    params=GenerationParams(max_new_tokens=12, temperature=0.7, top_k=10, seed=1),
                )
            )
            self.assertGreaterEqual(len(chunks), 1)
            output_text = "".join(chunks)
            self.assertIsInstance(output_text, str)
            self.assertGreater(len(output_text), 0)


if __name__ == "__main__":
    unittest.main()
