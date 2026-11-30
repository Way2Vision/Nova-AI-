"""End-to-end tests for PEFT benchmark import, human approval, and immutable publishing."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from nova_core.db.store import NovaStore
from nova_core.inference.hf_peft import verify_peft_artifact_hashes
from nova_core.service import handle_rpc


class TestPeftLifecycle(unittest.TestCase):
    def test_import_review_and_publish_peft_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            artifacts = root / "artifacts"
            candidate = artifacts / "runs" / "experiment_002"
            adapter = candidate / "adapter"
            tokenizer = candidate / "tokenizer"
            adapter.mkdir(parents=True)
            tokenizer.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"unit-test-adapter")
            (tokenizer / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (tokenizer / "tokenizer.json").write_text("{}", encoding="utf-8")
            candidate_manifest = {
                "artifact_type": "nova_hf_peft_adapter_candidate",
                "status": "candidate_not_published",
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "dataset_name": "NOVA-OASST1-GSM8K-Targeted-v2",
                "dataset_license_declaration": "Apache-2.0; MIT",
                "dataset_license_verified_by_nova": False,
                "base_model_license": "Apache-2.0",
                "train_examples": 5348,
                "evaluation_metrics": {"eval_loss": 1.21},
            }
            candidate_manifest_path = candidate / "candidate_manifest.json"
            candidate_manifest_path.write_text(json.dumps(candidate_manifest), encoding="utf-8")
            manifest_hash = hashlib.sha256(candidate_manifest_path.read_bytes()).hexdigest()

            store = NovaStore(artifacts / "nova.db")
            admin = store.create_user("admin@nova.local", "Admin", "secret123")
            registered = handle_rpc(
                "register_peft_candidate",
                {"user_id": admin["id"], "role": "admin", "candidate_dir": str(candidate)},
                repo_root=str(root),
            )
            checkpoint = registered["candidate"]["checkpoint_path"]
            self.assertEqual(registered["candidate"]["status"], "candidate")
            self.assertFalse(store.get_system_settings().get("production_checkpoint"))

            results = artifacts / "runs" / "evaluation_002"
            results.mkdir()
            summary = {
                "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
                "benchmark_sha256": "a" * 64,
                "benchmark_questions": 2,
                "candidate_manifests": {"experiment_002": manifest_hash},
                "models": {
                    "experiment_002": {
                        "auto_checked": 1,
                        "auto_passed": 1,
                        "auto_score": 1.0,
                        "human_review_required": 1,
                        "mean_latency_seconds": 0.2,
                        "categories": {},
                    }
                },
            }
            (results / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            raw = [
                {"model": "experiment_002", "id": "math-1", "score": {"eligible": True, "passed": True}},
                {"model": "experiment_002", "id": "manual-1", "score": {"eligible": False, "passed": None}},
            ]
            (results / "raw_results.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in raw), encoding="utf-8"
            )

            imported = handle_rpc(
                "import_peft_evaluation_report",
                {
                    "user_id": admin["id"],
                    "role": "admin",
                    "candidate_dir": str(candidate),
                    "results_dir": str(results),
                    "model_label": "experiment_002",
                },
                repo_root=str(root),
            )["report"]
            self.assertFalse(imported["passed_gate"])

            with self.assertRaisesRegex(ValueError, "explicit human and license review"):
                handle_rpc(
                    "promote_model_version",
                    {"user_id": admin["id"], "role": "admin", "checkpoint_path": checkpoint},
                    repo_root=str(root),
                )

            approved = handle_rpc(
                "approve_peft_evaluation_report",
                {
                    "user_id": admin["id"],
                    "role": "admin",
                    "report_id": imported["id"],
                    "reviewed_question_ids": ["manual-1"],
                    "human_review_passed": True,
                    "human_review_notes": "Reviewed every open-ended answer and verified factual quality.",
                    "dataset_license_review_passed": True,
                    "base_model_license_review_passed": True,
                    "license_review_notes": "Reviewed the source dataset and base model license terms.",
                },
                repo_root=str(root),
            )["report"]
            self.assertTrue(approved["passed_gate"])

            published = handle_rpc(
                "promote_model_version",
                {
                    "user_id": admin["id"],
                    "role": "admin",
                    "checkpoint_path": checkpoint,
                },
                repo_root=str(root),
            )
            release = published["release"]
            self.assertTrue(release["immutable"])
            self.assertTrue(Path(release["checkpoint_path"]).is_file())
            self.assertTrue(Path(release["tokenizer_path"]).is_dir())
            self.assertEqual(
                store.get_system_settings()["production_checkpoint"],
                release["checkpoint_path"],
            )
            release_manifest = json.loads(
                (Path(release["checkpoint_path"]).parent.parent / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(release_manifest["immutable_release"])
            verify_peft_artifact_hashes(
                Path(release["checkpoint_path"]).parent.parent,
                release_manifest["artifact_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
