"""Tests for NOVA AI configuration schemas and invariant validation."""

from pathlib import Path
import unittest

from nova_core.config.schema import (
    ConfigValidationError,
    ModelConfig,
    TrainConfig,
    load_model_config,
    load_train_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestConfigSchemas(unittest.TestCase):
    def test_load_all_preset_model_configs(self) -> None:
        model_dir = REPO_ROOT / "configs" / "model"
        configs = sorted(model_dir.glob("*.json"))
        self.assertGreaterEqual(len(configs), 4)
        for cfg_path in configs:
            cfg = load_model_config(cfg_path)
            self.assertEqual(cfg.d_model % cfg.n_heads, 0)
            self.assertEqual(cfg.n_heads % cfg.n_kv_heads, 0)
            self.assertEqual(cfg.head_dim % 2, 0)

    def test_load_all_train_configs(self) -> None:
        train_dir = REPO_ROOT / "configs" / "train"
        configs = sorted(train_dir.glob("*.json"))
        self.assertGreaterEqual(len(configs), 2)
        for cfg_path in configs:
            cfg = load_train_config(cfg_path)
            self.assertGreater(cfg.tokens_per_step, 0)

    def test_rejects_non_divisible_heads(self) -> None:
        with self.assertRaises(ConfigValidationError):
            ModelConfig(
                model_name="broken-heads",
                vocab_size=1024,
                max_seq_len=128,
                n_layers=2,
                d_model=384,
                n_heads=5,
                n_kv_heads=1,
                d_ff=1024,
            )

    def test_rejects_invalid_gqa_kv_heads(self) -> None:
        with self.assertRaises(ConfigValidationError):
            ModelConfig(
                model_name="broken-gqa",
                vocab_size=1024,
                max_seq_len=128,
                n_layers=2,
                d_model=384,
                n_heads=6,
                n_kv_heads=4,
                d_ff=1024,
            )

    def test_rejects_seq_len_exceeding_max_seq_len(self) -> None:
        model = load_model_config(REPO_ROOT / "configs/model/nova_nano_15m.json")
        train = TrainConfig(run_name="too-long", seq_len=model.max_seq_len + 64)
        with self.assertRaises(ConfigValidationError):
            train.validate_against_model(model)


if __name__ == "__main__":
    unittest.main()
