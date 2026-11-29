"""Regression tests for true PyTorch LoRA adapters.

The module is skipped cleanly in CPU preview environments without PyTorch.
"""
import unittest

try:
    import torch
except ImportError:  # pragma: no cover - exercised on minimal preview images
    torch = None

from nova_core.config.schema import ModelConfig


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TestNovaLoRA(unittest.TestCase):
    def _config(self):
        return ModelConfig(
            model_name="nova-lora-test",
            vocab_size=320,
            max_seq_len=16,
            n_layers=1,
            d_model=32,
            n_heads=2,
            n_kv_heads=1,
            d_ff=48,
            init_std=0.05,
            precision="fp32",
        )

    def test_adapter_parameters_are_low_rank_and_zero_initialized(self):
        from nova_core.model.transformer_torch import LoRAAdapter

        adapter = LoRAAdapter(32, 64, rank=4, alpha=8)
        self.assertEqual(tuple(adapter.A.shape), (4, 32))
        self.assertEqual(tuple(adapter.B.shape), (64, 4))
        self.assertTrue(torch.equal(adapter.B, torch.zeros_like(adapter.B)))
        self.assertEqual(adapter.scaling, 2.0)

    def test_only_adapter_weights_receive_gradients_in_lora_mode(self):
        from nova_core.model.transformer_torch import NovaTransformer

        model = NovaTransformer(self._config(), lora_rank=4, lora_alpha=8)
        for name, parameter in model.named_parameters():
            parameter.requires_grad = ".lora_" in name

        x = torch.randint(0, 320, (2, 8))
        y = torch.randint(0, 320, (2, 8))
        _, loss, _ = model(x, targets=y)
        self.assertIsNotNone(loss)
        loss.backward()

        adapter_grads = [
            p.grad for n, p in model.named_parameters() if ".lora_" in n
        ]
        base_grads = [
            p.grad for n, p in model.named_parameters() if ".lora_" not in n
        ]
        self.assertTrue(adapter_grads)
        self.assertTrue(any(g is not None for g in adapter_grads))
        self.assertTrue(all(g is None for g in base_grads))

    def test_adapter_checkpoint_round_trip(self):
        from nova_core.model.transformer_torch import NovaTransformer

        model = NovaTransformer(self._config(), lora_rank=4, lora_alpha=8)
        clone = NovaTransformer(self._config(), lora_rank=4, lora_alpha=8)
        clone.load_state_dict(model.state_dict())
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, clone.state_dict()[key]), key)

    def test_dpo_objective_is_finite_and_backpropagates(self):
        from nova_core.train.finetune import _dpo_pair_loss

        policy_chosen = torch.tensor([-2.0], requires_grad=True)
        policy_rejected = torch.tensor([-4.0], requires_grad=True)
        reference_chosen = torch.tensor([-3.0])
        reference_rejected = torch.tensor([-3.5])
        loss = _dpo_pair_loss(
            policy_chosen, policy_rejected,
            reference_chosen, reference_rejected,
            beta=0.1,
        )
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(policy_chosen.grad)
        self.assertIsNotNone(policy_rejected.grad)
        self.assertLess(float(policy_chosen.grad.item()), 0.0)
        self.assertGreater(float(policy_rejected.grad.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
