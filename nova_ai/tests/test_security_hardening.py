"""Regression tests for dataset provenance, SSRF redirects, and RPC authorization."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch
from datetime import datetime, timedelta, timezone
from urllib.request import Request

from nova_core.data.registry import DatasetRegistry, normalize_training_license
from nova_core.db.store import NovaStore
from nova_core.config.schema import ModelConfig, TrainConfig
from nova_core.service import _resolve_published_checkpoint, handle_rpc
from nova_core.memory.manager import MemoryManager
from nova_core.ops.scheduler import promote_with_gate, run_due_scheduled_tasks
from nova_core.tools.registry import ToolExecutionError, ToolRegistry, _PublicRedirectHandler, _connect_to_public_address, _validate_public_http_url, user_workspace_path


class TestSecurityHardening(unittest.TestCase):
    def test_license_is_an_exact_identifier_not_a_substring(self):
        self.assertEqual(normalize_training_license("Apache-2.0"), "apache-2.0")
        self.assertEqual(normalize_training_license("MIT License"), "mit")
        self.assertEqual(normalize_training_license("User-Owned"), "user-owned")
        with self.assertRaises(ValueError):
            normalize_training_license("not Apache-2.0")
        with self.assertRaises(ValueError):
            normalize_training_license("unknown-license")

    def test_public_url_validator_rejects_credentials_and_private_targets(self):
        with self.assertRaises(ToolExecutionError):
            _validate_public_http_url("https://user:password@example.com/data")
        with self.assertRaises(ToolExecutionError):
            _validate_public_http_url("http://127.0.0.1/private")
        with self.assertRaises(ToolExecutionError):
            _validate_public_http_url("http://169.254.169.254/latest/meta-data")

    def test_dns_rebinding_is_blocked_at_socket_connect_time(self):
        private_dns_answer = [
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", 80))
        ]
        # Even if a hostname was public during initial validation, a changed DNS
        # answer is revalidated immediately before opening the socket.
        with patch(
            "nova_core.tools.registry.socket.getaddrinfo",
            return_value=private_dns_answer,
        ):
            with self.assertRaises(ToolExecutionError):
                _connect_to_public_address("public.example", 80, 5)

    def test_redirect_handler_blocks_redirect_to_private_network(self):
        handler = _PublicRedirectHandler()
        request = Request("https://public.example/resource")
        with self.assertRaises(ToolExecutionError):
            handler.redirect_request(
                request,
                None,
                302,
                "Found",
                {},
                "http://127.0.0.1:8080/admin",
            )

    def test_dataset_redirect_must_remain_on_allowed_domains(self):
        handler = _PublicRedirectHandler(("huggingface.co",))
        request = Request("https://huggingface.co/dataset")
        with self.assertRaises(ToolExecutionError):
            handler.redirect_request(
                request,
                None,
                302,
                "Found",
                {},
                "https://attacker.example/payload",
            )

    def test_production_admin_is_bootstrapped_by_configured_email_not_first_visitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = NovaStore(Path(tmp) / "users.db")
            with patch.dict(
                "os.environ",
                {
                    "NODE_ENV": "production",
                    "NOVA_BOOTSTRAP_ADMIN_EMAIL": "owner@nova.local",
                },
                clear=False,
            ):
                first = store.create_user("attacker@nova.local", "First Visitor", "secret123")
                owner = store.create_user("owner@nova.local", "Owner", "secret123")
            self.assertEqual(first["role"], "user")
            self.assertEqual(owner["role"], "admin")

    def test_agent_cannot_bypass_separate_destructive_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = NovaStore(root / "artifacts" / "nova.db")
            user = store.create_user("user@nova.local", "User", "secret123")
            workspace = user_workspace_path(root / "artifacts" / "workspace", user["id"])
            workspace.mkdir(parents=True)
            (workspace / "remove-me.txt").write_text("keep me until approved", encoding="utf-8")

            result = handle_rpc(
                "run_agent_task",
                {
                    "user_id": user["id"],
                    "goal": "Delete file remove-me.txt",
                    "auto_approve": True,
                },
                repo_root=str(root),
            )
            self.assertEqual(result["task"]["status"], "waiting_approval")
            self.assertTrue((workspace / "remove-me.txt").exists())


    def test_user_workspaces_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = user_workspace_path(root / "workspace", "account-one")
            second = user_workspace_path(root / "workspace", "account-two")
            self.assertNotEqual(first, second)
            first.mkdir(parents=True)
            (first / "private.txt").write_text("private data", encoding="utf-8")
            store = NovaStore(root / "nova.db")
            user = store.create_user("other@nova.local", "Other", "secret123")
            tools = ToolRegistry(second, store, MemoryManager(store))
            result = tools.execute(
                "file_ops",
                user["id"],
                {"action": "read", "path": "private.txt"},
            )
            self.assertEqual(result["status"], "error")

    def test_code_execution_fails_closed_in_production(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = NovaStore(root / "nova.db")
            user = store.create_user("secure@nova.local", "Secure", "secret123")
            tools = ToolRegistry(root / "workspace", store, MemoryManager(store))
            with patch.dict("os.environ", {"NODE_ENV": "production"}, clear=False):
                result = tools.execute(
                    "python_exec",
                    user["id"],
                    {"code": "print('must not run')"},
                )
            self.assertEqual(result["status"], "error")
            self.assertIn("not an OS-level sandbox", result["error"])

    def test_due_scheduler_executes_once_then_respects_interval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = NovaStore(root / "artifacts" / "nova.db")
            user = store.create_user("schedule@nova.local", "Scheduler", "secret123")
            store.create_scheduled_task(
                user_id=user["id"],
                name="Hourly memory lookup",
                interval_label="hourly",
                tool_name="memory_tool",
                tool_args={"action": "search", "query": "NOVA"},
            )
            memory = MemoryManager(store)
            now = datetime.now(timezone.utc)

            first = run_due_scheduled_tasks(
                store=store,
                memory=memory,
                artifacts_dir=root / "artifacts",
                now=now,
            )
            self.assertEqual(len(first["executed"]), 1)
            self.assertEqual(first["executed"][0]["status"], "ok")

            second = run_due_scheduled_tasks(
                store=store,
                memory=memory,
                artifacts_dir=root / "artifacts",
                now=now + timedelta(minutes=10),
            )
            self.assertEqual(second["executed"], [])

    def test_scheduled_task_claim_is_atomic_across_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = NovaStore(Path(tmp) / "nova.db")
            user = store.create_user("atomic@nova.local", "Atomic", "secret123")
            task = store.create_scheduled_task(
                user_id=user["id"],
                name="Atomic task",
                interval_label="hourly",
                tool_name="memory_tool",
                tool_args={"action": "search", "query": "NOVA"},
            )
            now = datetime.now(timezone.utc)
            with ThreadPoolExecutor(max_workers=8) as pool:
                claims = list(pool.map(
                    lambda _index: store.claim_scheduled_task_run(
                        task["id"], 3600, now
                    ),
                    range(8),
                ))
            self.assertEqual(sum(claims), 1)

    def test_service_rejects_training_jobs_that_fail_hardware_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_root = root / "nova_ai"
            store = NovaStore(repo_root / "artifacts" / "nova.db")
            user = store.create_user("hardware@nova.local", "Hardware", "secret123")
            model = ModelConfig(
                model_name="tiny-test",
                vocab_size=280,
                max_seq_len=32,
                n_layers=1,
                d_model=32,
                n_heads=2,
                n_kv_heads=1,
                d_ff=64,
                precision="fp32",
            )
            train = TrainConfig(
                run_name="blocked-run",
                device="cpu",
                micro_batch_size=1,
                grad_accum_steps=1,
                seq_len=32,
                max_steps=10,
                warmup_steps=2,
                mixed_precision="fp32",
            )
            with patch(
                "nova_core.hardware.probe.assess_training_feasibility",
                return_value={"feasible": False, "warnings": ["simulated RAM limit"]},
            ):
                with self.assertRaisesRegex(ValueError, "simulated RAM limit"):
                    handle_rpc(
                        "create_training_job",
                        {
                            "user_id": user["id"],
                            "role": "admin",
                            "model_config": model.to_dict(),
                            "train_config": train.to_dict(),
                        },
                        repo_root=str(repo_root),
                    )
            self.assertEqual(store.list_training_jobs(user["id"]), [])

    def test_training_job_limits_enforce_per_user_and_global_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = NovaStore(Path(tmp) / "nova.db")
            first = store.create_user("train-one@nova.local", "Train One", "secret123")
            second = store.create_user("train-two@nova.local", "Train Two", "secret123")
            store.create_training_job(
                first["id"], "first", "tiny", "starter", "pure", {}, 10,
                max_active_jobs=1,
            )
            with self.assertRaisesRegex(ValueError, "maximum number of active"):
                store.create_training_job(
                    first["id"], "second", "tiny", "starter", "pure", {}, 10,
                    max_active_jobs=1,
                )
            with self.assertRaisesRegex(ValueError, "capacity"):
                store.create_training_job(
                    second["id"], "third", "tiny", "starter", "pure", {}, 10,
                    max_active_jobs=1,
                )

    def test_custom_datasets_are_private_to_their_owner(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            store = NovaStore(root / "artifacts" / "nova.db")
            owner = store.create_user("dataset-owner@nova.local", "Owner", "secret123")
            other = store.create_user("dataset-other@nova.local", "Other", "secret123")
            registry = DatasetRegistry(root, store)
            registry.ingest_texts(
                dataset_id="private_notes",
                name="Private Notes",
                raw_texts=["This private training record belongs to its uploader."],
                source="User upload",
                license_name="User-Owned",
                user_id=owner["id"],
            )

            with self.assertRaisesRegex(ValueError, "already owned"):
                registry.ingest_texts(
                    dataset_id="private_notes",
                    name="Overwrite Attempt",
                    raw_texts=["An attacker attempts to replace the owner's private data."],
                    source="Other user",
                    license_name="User-Owned",
                    user_id=other["id"],
                )

            with self.assertRaisesRegex(ValueError, "Admin role required"):
                handle_rpc(
                    "list_dataset_catalog",
                    {"user_id": other["id"], "role": "user"},
                    repo_root=str(root),
                )
            with self.assertRaisesRegex(ValueError, "Admin role required"):
                handle_rpc(
                    "preview_dataset",
                    {"user_id": other["id"], "role": "user", "dataset_id": "private_notes"},
                    repo_root=str(root),
                )
            with self.assertRaisesRegex(ValueError, "Admin role required"):
                handle_rpc(
                    "delete_dataset",
                    {"user_id": other["id"], "role": "user", "dataset_id": "private_notes"},
                    repo_root=str(root),
                )
            with self.assertRaisesRegex(ValueError, "dataset owner"):
                handle_rpc(
                    "create_training_job",
                    {
                        "user_id": other["id"],
                        "role": "admin",
                        "dataset_id": "private_notes",
                        "model_config": {},
                        "train_config": {},
                    },
                    repo_root=str(root),
                )
            with self.assertRaisesRegex(ValueError, "dataset owner"):
                registry.delete_custom_dataset("private_notes", user_id=other["id"], role="user")
            self.assertTrue(registry.delete_custom_dataset("private_notes", user_id=owner["id"], role="user"))

    def test_private_custom_dataset_candidate_cannot_be_promoted_to_shared_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            artifacts = root / "artifacts"
            store = NovaStore(artifacts / "nova.db")
            admin = store.create_user("model-admin@nova.local", "Admin", "secret123")
            owner = store.create_user("private-model-owner@nova.local", "Owner", "secret123")
            DatasetRegistry(root, store).ingest_texts(
                dataset_id="private_model_data",
                name="Private Model Data",
                raw_texts=["Private material owned by one account for model training."],
                source="User upload",
                license_name="User-Owned",
                user_id=owner["id"],
            )
            run_dir = artifacts / "runs" / "private_candidate"
            ckpt = run_dir / "checkpoints" / "latest.nvckpt.json"
            tok = run_dir / "tokenizer.json"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_text("{}", encoding="utf-8")
            tok.write_text("{}", encoding="utf-8")
            (run_dir / "run_manifest.json").write_text(
                __import__("json").dumps({
                    "dataset_id": "private_model_data",
                    "created_by": owner["id"],
                    "dataset_owner_id": owner["id"],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "another user's private dataset"):
                promote_with_gate(
                    store=store,
                    checkpoint_path=str(ckpt),
                    user_id=admin["id"],
                    artifacts_dir=artifacts,
                    force_eval=False,
                )

    def test_sft_run_name_cannot_escape_managed_runs_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            artifacts = root / "artifacts"
            run_dir = artifacts / "runs" / "base_model"
            checkpoint = run_dir / "checkpoints" / "latest.nvckpt.json"
            tokenizer = run_dir / "tokenizer.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text("{}", encoding="utf-8")
            tokenizer.write_text("{}", encoding="utf-8")
            store = NovaStore(artifacts / "nova.db")
            admin = store.create_user("sft-admin@nova.local", "SFT Admin", "secret123")
            store.update_system_settings({
                "active_checkpoint": str(checkpoint),
                "active_tokenizer": str(tokenizer),
            })
            with self.assertRaisesRegex(ValueError, "run name"):
                handle_rpc(
                    "run_sft_finetune",
                    {
                        "user_id": admin["id"],
                        "role": "admin",
                        "dataset_id": "nova_chatgpt_omni_curriculum",
                        "run_name": "../escape",
                    },
                    repo_root=str(root),
                )
            self.assertFalse((artifacts / "escape").exists())

    def test_generic_settings_cannot_change_model_publication_pointers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            store = NovaStore(root / "artifacts" / "nova.db")
            admin = store.create_user("settings-admin@nova.local", "Admin", "secret123")
            with self.assertRaisesRegex(ValueError, "Model checkpoint pointers"):
                handle_rpc(
                    "update_settings",
                    {
                        "user_id": admin["id"],
                        "role": "admin",
                        "updates": {"production_checkpoint": "/tmp/unapproved-model.pt"},
                    },
                    repo_root=str(root),
                )

    def test_only_admins_can_train_list_or_control_shared_model_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            store = NovaStore(root / "artifacts" / "nova.db")
            user = store.create_user("chat-user@nova.local", "Chat User", "secret123")
            payload = {"user_id": user["id"], "role": "user"}
            for action, args in (
                ("create_training_job", {**payload, "model_config": {}, "train_config": {}}),
                ("list_training_jobs", payload),
                ("run_sft_finetune", payload),
                ("control_training_job", {**payload, "job_id": "missing", "signal": "stopped"}),
            ):
                with self.subTest(action=action):
                    with self.assertRaisesRegex(ValueError, "Admin role required"):
                        handle_rpc(action, args, repo_root=str(root))

    def test_candidate_cannot_be_promoted_while_training_job_is_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            artifacts = root / "artifacts"
            store = NovaStore(artifacts / "nova.db")
            admin = store.create_user("active-job-admin@nova.local", "Admin", "secret123")
            job = store.create_training_job(
                admin["id"], "active-candidate", "NOVA Candidate",
                "nova_basic_conversations", "pure", {}, 100,
            )
            run_dir = artifacts / "runs" / job["id"]
            checkpoint = run_dir / "checkpoints" / "latest.nvckpt.json"
            tokenizer = run_dir / "tokenizer.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text("in-progress checkpoint", encoding="utf-8")
            tokenizer.write_text("in-progress tokenizer", encoding="utf-8")
            store.update_training_job(
                job["id"],
                status="running",
                checkpoint_path=str(checkpoint),
                tokenizer_path=str(tokenizer),
            )
            with self.assertRaisesRegex(ValueError, "must finish successfully"):
                promote_with_gate(
                    store=store,
                    checkpoint_path=str(checkpoint),
                    user_id=admin["id"],
                    artifacts_dir=artifacts,
                    force_eval=False,
                )

    def test_promotion_publishes_an_immutable_checkpoint_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            artifacts = root / "artifacts"
            store = NovaStore(artifacts / "nova.db")
            admin = store.create_user("release-admin@nova.local", "Release Admin", "secret123")
            run_dir = artifacts / "runs" / "candidate_run"
            checkpoint = run_dir / "checkpoints" / "latest.nvckpt.json"
            tokenizer = run_dir / "tokenizer.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text("candidate checkpoint v1", encoding="utf-8")
            tokenizer.write_text("candidate tokenizer v1", encoding="utf-8")
            (run_dir / "run_manifest.json").write_text(
                __import__("json").dumps({
                    "run_id": "candidate_run",
                    "model_name": "NOVA Candidate",
                    "dataset_id": "nova_basic_conversations",
                    "steps_completed": 20,
                }),
                encoding="utf-8",
            )
            report = {
                "id": "passing-evaluation",
                "passed_gate": True,
                "overall_score": 96.0,
            }
            with patch("nova_core.ops.scheduler.run_evaluation", return_value=report):
                result = promote_with_gate(
                    store=store,
                    checkpoint_path=str(checkpoint),
                    user_id=admin["id"],
                    artifacts_dir=artifacts,
                    force_eval=True,
                )

            release_checkpoint = Path(result["release"]["checkpoint_path"])
            self.assertTrue(release_checkpoint.is_file())
            self.assertNotEqual(release_checkpoint.resolve(), checkpoint.resolve())
            self.assertEqual(release_checkpoint.read_text(encoding="utf-8"), "candidate checkpoint v1")
            self.assertEqual(
                store.get_system_settings()["production_checkpoint"],
                str(release_checkpoint),
            )
            checkpoint.write_text("candidate checkpoint changed after publication", encoding="utf-8")
            self.assertEqual(
                release_checkpoint.read_text(encoding="utf-8"),
                "candidate checkpoint v1",
            )

    def test_end_user_model_resolution_never_falls_back_to_unpublished_active_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "nova_ai"
            artifacts = root / "artifacts"
            store = NovaStore(artifacts / "nova.db")
            run_dir = artifacts / "runs" / "published_test_release"
            checkpoint = run_dir / "checkpoints" / "latest.nvckpt.json"
            tokenizer = run_dir / "tokenizer.json"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_text("{}", encoding="utf-8")
            tokenizer.write_text("{}", encoding="utf-8")
            (run_dir / "run_manifest.json").write_text(
                __import__("json").dumps({"immutable_release": True}),
                encoding="utf-8",
            )
            store.update_system_settings({
                "active_checkpoint": str(checkpoint),
                "active_tokenizer": str(tokenizer),
            })
            self.assertEqual(_resolve_published_checkpoint(artifacts, store), ("", ""))

            store.upsert_model_version({
                "model_name": "NOVA Candidate",
                "checkpoint_path": str(checkpoint),
                "tokenizer_path": str(tokenizer),
                "train_type": "pretrain",
                "step": 10,
                "status": "production",
            })
            store.update_system_settings({"production_checkpoint": str(checkpoint)})
            self.assertEqual(
                _resolve_published_checkpoint(artifacts, store),
                (str(checkpoint), str(tokenizer)),
            )

    def test_checkpoint_activation_is_admin_only_and_path_confined(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Admin role required"):
                handle_rpc(
                    "select_checkpoint",
                    {
                        "user_id": "regular-user",
                        "role": "user",
                        "checkpoint_path": str(root / "outside.pt"),
                    },
                    repo_root=str(root),
                )
            with self.assertRaisesRegex(ValueError, "inside NOVA"):
                handle_rpc(
                    "select_checkpoint",
                    {
                        "user_id": "admin-user",
                        "role": "admin",
                        "checkpoint_path": str(root / "outside.pt"),
                    },
                    repo_root=str(root),
                )
            managed = root / "artifacts" / "runs" / "candidate" / "checkpoints" / "latest.pt"
            managed.parent.mkdir(parents=True)
            managed.write_bytes(b"test")
            with patch.dict("os.environ", {"NODE_ENV": "production"}, clear=False):
                with self.assertRaisesRegex(ValueError, "evaluation"):
                    handle_rpc(
                        "select_checkpoint",
                        {
                            "user_id": "admin-user",
                            "role": "admin",
                            "checkpoint_path": str(managed),
                        },
                        repo_root=str(root),
                    )


if __name__ == "__main__":
    unittest.main()
