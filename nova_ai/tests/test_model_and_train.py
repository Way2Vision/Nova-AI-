"""Tests for NOVA Transformer forward pass, exact analytical gradients, training & checkpoints."""

from pathlib import Path
import tempfile
import unittest

from nova_core.config.schema import ModelConfig, TrainConfig
from nova_core.model.pure_transformer import PureNovaTransformer
from nova_core.train.engine import TrainingEngine


class TestModelAndTraining(unittest.TestCase):
    def _tiny_config(self) -> ModelConfig:
        return ModelConfig(
            model_name="nova-test-tiny",
            vocab_size=320,
            max_seq_len=32,
            n_layers=1,
            d_model=32,
            n_heads=2,
            n_kv_heads=1,
            d_ff=32,
            init_std=0.05,
            precision="fp32",
        )

    def test_causal_invariance(self) -> None:
        cfg = self._tiny_config()
        model = PureNovaTransformer(cfg, seed=7)
        logits_a, _ = model.forward_sequence([10, 20, 30, 40])
        logits_b, _ = model.forward_sequence([10, 20, 99, 120])

        # Changing tokens at index 2 & 3 must NEVER alter logits at index 0 & 1
        for pos in (0, 1):
            for a_val, b_val in zip(logits_a[pos], logits_b[pos]):
                self.assertAlmostEqual(a_val, b_val, places=10)

    def test_analytical_gradients_match_finite_difference(self) -> None:
        cfg = self._tiny_config()
        model = PureNovaTransformer(cfg, seed=11)
        x_seq = [12, 45, 78, 33]
        y_seq = [45, 78, 33, 99]

        grads = model.zero_grads()
        model.loss_and_backward(x_seq, y_seq, grads, loss_scale=1.0)

        eps = 1e-5
        checks = [
            ("tok_emb", model.params["tok_emb"][12], grads["tok_emb"][12], 3),
            ("wq", model.params["layers"][0]["wq"][2], grads["layers"][0]["wq"][2], 4),
            ("wk", model.params["layers"][0]["wk"][1], grads["layers"][0]["wk"][1], 2),
            ("w_gate", model.params["layers"][0]["w_gate"][0], grads["layers"][0]["w_gate"][0], 5),
            ("w_down", model.params["layers"][0]["w_down"][3], grads["layers"][0]["w_down"][3], 1),
            ("final_norm", model.params["final_norm"], grads["final_norm"], 4),
        ]

        for name, param_vec, grad_vec, idx in checks:
            orig = param_vec[idx]
            param_vec[idx] = orig + eps
            loss_plus = model.evaluate_loss([(x_seq, y_seq)])
            param_vec[idx] = orig - eps
            loss_minus = model.evaluate_loss([(x_seq, y_seq)])
            param_vec[idx] = orig
            num_grad = (loss_plus - loss_minus) / (2.0 * eps)
            self.assertAlmostEqual(
                grad_vec[idx],
                num_grad,
                places=4,
                msg=f"Gradient mismatch for {name}[{idx}]: analytic={grad_vec[idx]} vs num={num_grad}",
            )

    def test_training_reduces_loss_and_resumes_checkpoint(self) -> None:
        cfg = ModelConfig(
            model_name="nova-smoke-train",
            vocab_size=320,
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
            run_name="smoke-test",
            seed=42,
            device="cpu",
            micro_batch_size=2,
            grad_accum_steps=1,
            seq_len=16,
            max_steps=8,
            learning_rate=8e-3,
            min_learning_rate=1e-3,
            warmup_steps=2,
            mixed_precision="fp32",
            checkpoint_interval=4,
            eval_interval=4,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            engine = TrainingEngine(cfg, train_cfg, output_dir=tmpdir, backend="pure")
            result = engine.run(dataset_id="nova_core_foundations")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["steps_completed"], 8)
            first_loss = result["history"][0]["train_loss"]
            last_loss = result["history"][-1]["train_loss"]
            self.assertLess(last_loss, first_loss)
            self.assertTrue(Path(result["latest_checkpoint"]).exists())

            # Resume from step 8 to step 10
            resumed_cfg = TrainConfig(**{**train_cfg.to_dict(), "max_steps": 10})
            engine_resume = TrainingEngine(cfg, resumed_cfg, output_dir=tmpdir, backend="pure")
            resumed = engine_resume.run(
                dataset_id="nova_core_foundations",
                resume_checkpoint=result["latest_checkpoint"],
            )
            self.assertEqual(resumed["steps_completed"], 10)
            self.assertEqual(len(resumed["history"]), 10)


if __name__ == "__main__":
    unittest.main()
