"""Tests for NOVA Hugging Face/PEFT prompt adaptation and release safety."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from nova_core.db.store import NovaStore
from nova_core.inference.hf_peft import load_published_peft_provider, nova_prompt_to_messages
from nova_core.service import handle_rpc


class TestHuggingFacePeftProvider(unittest.TestCase):
    def test_internal_nova_roles_convert_to_chat_messages(self) -> None:
        prompt = (
            "<|system|>Be concise.<|eos|>"
            "<|user|>What is 2 + 2?<|eos|>"
            "<|assistant|>Four.<|eos|>"
            "<|user|>And 3 + 3?<|eos|>"
            "<|assistant|>"
        )
        self.assertEqual(
            nova_prompt_to_messages(prompt),
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "Four."},
                {"role": "user", "content": "And 3 + 3?"},
            ],
        )

    def test_plain_prompt_becomes_user_message(self) -> None:
        self.assertEqual(
            nova_prompt_to_messages("Explain gravity."),
            [{"role": "user", "content": "Explain gravity."}],
        )

    def test_candidate_adapter_cannot_be_loaded_as_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            release = {
                "immutable_release": False,
                "model_format": "huggingface_peft",
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "adapter_path": str(adapter),
                "tokenizer_path": str(root / "tokenizer"),
            }
            (root / "run_manifest.json").write_text(json.dumps(release), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not an immutable published release"):
                load_published_peft_provider(adapter / "adapter_config.json", root / "tokenizer")

    def test_admin_can_register_candidate_without_publishing_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            candidate = root / "artifacts" / "runs" / "experiment_002"
            adapter = candidate / "adapter"
            tokenizer = candidate / "tokenizer"
            adapter.mkdir(parents=True)
            tokenizer.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"test-adapter")
            (tokenizer / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            manifest = {
                "artifact_type": "nova_hf_peft_adapter_candidate",
                "status": "candidate_not_published",
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "train_examples": 5348,
                "evaluation_metrics": {"eval_loss": 1.21},
            }
            (candidate / "candidate_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            store = NovaStore(root / "artifacts" / "nova.db")
            user = store.create_user("admin@nova.local", "Admin", "secret123")

            result = handle_rpc(
                "register_peft_candidate",
                {
                    "user_id": user["id"],
                    "role": "admin",
                    "candidate_dir": str(candidate),
                },
                repo_root=str(root),
            )

            self.assertEqual(result["candidate"]["status"], "candidate")
            self.assertEqual(result["manifest"]["model_format"], "huggingface_peft")
            self.assertFalse(result["manifest"]["immutable_release"])
            self.assertEqual(store.get_system_settings().get("production_checkpoint", ""), "")
            self.assertEqual(len(store.list_model_versions()), 1)

    def test_candidate_registration_rejects_paths_outside_managed_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            outside = Path(tmp) / "outside"
            outside.mkdir()
            store = NovaStore(root / "artifacts" / "nova.db")
            user = store.create_user("admin@nova.local", "Admin", "secret123")
            with self.assertRaisesRegex(ValueError, "inside NOVA's managed"):
                handle_rpc(
                    "register_peft_candidate",
                    {"user_id": user["id"], "role": "admin", "candidate_dir": str(outside)},
                    repo_root=str(root),
                )


if __name__ == "__main__":
    unittest.main()
