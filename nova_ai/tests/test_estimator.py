"""Tests for NOVA AI analytical parameter counter and VRAM/FLOPs estimator."""

from pathlib import Path
import unittest

from nova_core.config.schema import load_model_config, load_train_config
from nova_core.hardware.estimator import count_parameters, estimate_training_resources

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestHardwareEstimator(unittest.TestCase):
    def test_nova_nano_parameter_math(self) -> None:
        cfg = load_model_config(REPO_ROOT / "configs/model/nova_nano_15m.json")
        breakdown = count_parameters(cfg)
        self.assertEqual(breakdown.token_embeddings, 16384 * 384)
        self.assertEqual(breakdown.lm_head, 0)  # Tied embeddings
        self.assertEqual(breakdown.total_params, 15_733_632)
        self.assertEqual(
            breakdown.total_params,
            breakdown.token_embeddings
            + breakdown.positional_embeddings
            + breakdown.all_layers
            + breakdown.final_norm
            + breakdown.lm_head,
        )

    def test_activation_checkpointing_reduces_vram(self) -> None:
        model = load_model_config(REPO_ROOT / "configs/model/nova_micro_125m.json")
        train_with_ckpt = load_train_config(REPO_ROOT / "configs/train/single_gpu_pretrain.json")
        train_no_ckpt = load_train_config(REPO_ROOT / "configs/train/single_gpu_pretrain.json")
        # Rebuild without activation checkpointing
        from dataclasses import replace

        train_no_ckpt = replace(train_no_ckpt, activation_checkpointing=False)
        est_ckpt = estimate_training_resources(model, train_with_ckpt)
        est_no_ckpt = estimate_training_resources(model, train_no_ckpt)
        self.assertLess(est_ckpt.activations_gib, est_no_ckpt.activations_gib)
        self.assertLess(est_ckpt.total_training_vram_gib, est_no_ckpt.total_training_vram_gib)

    def test_chinchilla_tokens_equal_20x_params(self) -> None:
        model = load_model_config(REPO_ROOT / "configs/model/nova_small_350m.json")
        train = load_train_config(REPO_ROOT / "configs/train/single_gpu_pretrain.json")
        est = estimate_training_resources(model, train)
        self.assertEqual(est.chinchilla_optimal_tokens, 20 * est.total_params)


if __name__ == "__main__":
    unittest.main()
