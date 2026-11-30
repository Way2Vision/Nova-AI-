"""Python runtime service bridge for NOVA AI (DB, Training Worker, Inference, Agent, Tools, Memory)."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import sys
from typing import Any

from nova_core.agent.orchestrator import AgentOrchestrator
from nova_core.config.schema import ModelConfig, TrainConfig, load_model_config
from nova_core.data.starter_corpus import STARTER_DATASETS, get_dataset_texts
from nova_core.db.store import NovaStore
from nova_core.inference.provider import GenerationParams, load_provider_from_checkpoint
from nova_core.memory.manager import MemoryManager
from nova_core.tools.registry import ToolRegistry, user_workspace_path
from nova_core.train.engine import TrainingEngine


def _paths(repo_root: str | None = None) -> tuple[Path, Path, NovaStore, MemoryManager, ToolRegistry, AgentOrchestrator]:
    root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    store = NovaStore(artifacts / "nova.db")
    memory = MemoryManager(store)
    tools = ToolRegistry(artifacts / "workspace", store, memory)
    agent = AgentOrchestrator(store, tools, memory)
    return root, artifacts, store, memory, tools, agent


def handle_rpc(action: str, payload: dict[str, Any], repo_root: str | None = None) -> dict[str, Any]:
    root, artifacts, store, memory, tools, agent = _paths(repo_root)
    user_id = str(payload.get("user_id") or "")
    role = str(payload.get("role") or "")
    if user_id:
        tools = ToolRegistry(user_workspace_path(artifacts / "workspace", user_id), store, memory)
        agent = AgentOrchestrator(store, tools, memory)

    def require_admin() -> None:
        if role != "admin":
            raise ValueError("Admin role required for this operation.")

    def resolve_checkpoint_path(raw_path: str) -> Path:
        candidate = Path(raw_path).expanduser().resolve()
        runs_root = (artifacts / "runs").resolve()
        try:
            candidate.relative_to(runs_root)
        except ValueError as exc:
            raise ValueError("Checkpoint must be inside NOVA's managed artifacts/runs directory.") from exc
        if not candidate.is_file():
            raise ValueError("Checkpoint file does not exist.")
        if not (candidate.name.endswith(".nvckpt.json") or candidate.suffix == ".pt" or candidate.name == "adapter_config.json"):
            raise ValueError("Unsupported checkpoint format.")
        return candidate

    if action == "register_peft_candidate":
        require_admin()
        candidate_raw = str(payload.get("candidate_dir") or "")
        runs_root = (artifacts / "runs").resolve()
        candidate_dir = Path(candidate_raw).expanduser().resolve()
        try:
            candidate_dir.relative_to(runs_root)
        except ValueError as exc:
            raise ValueError("Candidate directory must be inside NOVA's managed artifacts/runs directory.") from exc
        if candidate_dir == runs_root or candidate_dir.name.startswith("published_") or not candidate_dir.is_dir():
            raise ValueError("A valid, unpublished candidate directory is required.")
        manifest_path = candidate_dir / "candidate_manifest.json"
        if not manifest_path.is_file():
            raise ValueError("candidate_manifest.json is missing.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("artifact_type") != "nova_hf_peft_adapter_candidate":
            raise ValueError("Unsupported candidate artifact type.")
        if manifest.get("status") != "candidate_not_published":
            raise ValueError("Only candidate_not_published artifacts can be registered.")
        base_model = str(manifest.get("base_model") or "").strip()
        if not base_model or len(base_model) > 256:
            raise ValueError("Candidate manifest has an invalid base model.")
        adapter_dir = (candidate_dir / "adapter").resolve()
        tokenizer_dir = (candidate_dir / "tokenizer").resolve()
        for folder in (adapter_dir, tokenizer_dir):
            try:
                folder.relative_to(candidate_dir)
            except ValueError as exc:
                raise ValueError("Candidate artifact paths must remain inside the candidate directory.") from exc
        required_adapter_files = (adapter_dir / "adapter_config.json", adapter_dir / "adapter_model.safetensors")
        if not all(path.is_file() for path in required_adapter_files):
            raise ValueError("PEFT adapter config or safetensors weights are missing.")
        if not tokenizer_dir.is_dir() or not (tokenizer_dir / "tokenizer_config.json").is_file():
            raise ValueError("Saved Hugging Face tokenizer directory is missing or incomplete.")
        run_manifest_path = candidate_dir / "run_manifest.json"
        if run_manifest_path.exists():
            raise ValueError("Candidate already has a run_manifest.json; refusing to overwrite it.")
        import hashlib
        candidate_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        run_manifest = {
            **manifest,
            "run_id": candidate_dir.name,
            "model_name": f"NOVA {candidate_dir.name}",
            "model_format": "huggingface_peft",
            "adapter_path": str(adapter_dir),
            "checkpoint_path": str(required_adapter_files[0]),
            "tokenizer_path": str(tokenizer_dir),
            "candidate_manifest_sha256": candidate_hash,
            "immutable_release": False,
            "registered_by": user_id,
        }
        run_manifest_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
        version = store.upsert_model_version({
            "model_name": run_manifest["model_name"],
            "checkpoint_path": str(required_adapter_files[0]),
            "tokenizer_path": str(tokenizer_dir),
            "train_type": "qlora",
            "step": 0,
            "train_loss": manifest.get("evaluation_metrics", {}).get("eval_loss"),
            "status": "candidate",
        })
        store.log_audit(user_id, "model:register_peft_candidate", candidate_dir.name, "ok", {
            "base_model": base_model,
            "candidate_manifest_sha256": candidate_hash,
        })
        return {"candidate": version, "manifest": run_manifest}

    # --- Auth & Users ---
    if action == "auth_status":
        return {"has_users": store.has_any_user()}

    if action == "auth_register":
        user = store.create_user(
            email=payload["email"],
            display_name=payload.get("display_name", ""),
            password=payload["password"],
        )
        store.log_audit(user["id"], "auth:register", user["email"], "ok", {"role": user["role"]})
        return {"user": user}

    if action == "auth_login":
        user = store.authenticate_user(payload["email"], payload["password"])
        if not user:
            store.log_audit(None, "auth:login", payload.get("email", ""), "denied")
            raise ValueError("Invalid email or password.")
        store.log_audit(user["id"], "auth:login", user["email"], "ok")
        return {"user": user}

    if action == "get_user":
        user = store.get_user_by_id(payload["user_id"])
        if not user:
            raise ValueError("User not found.")
        return {"user": user}

    if action == "update_preferences":
        user = store.update_user_preferences(payload["user_id"], payload.get("preferences", {}))
        return {"user": user}

    # --- Conversations & Messages ---
    if action == "list_conversations":
        return {
            "conversations": store.list_conversations(
                payload["user_id"], search=payload.get("search", "")
            )
        }

    if action == "create_conversation":
        conv = store.create_conversation(
            user_id=payload["user_id"],
            title=payload.get("title", "New Conversation"),
            system_prompt=payload.get("system_prompt", ""),
            model_checkpoint=payload.get("model_checkpoint", ""),
        )
        return {"conversation": conv}

    if action == "get_conversation_detail":
        conv = store.get_conversation(payload["conversation_id"], payload["user_id"])
        if not conv:
            raise ValueError("Conversation not found.")
        msgs = store.list_messages(conv["id"])
        return {"conversation": conv, "messages": msgs}

    if action == "update_conversation":
        conv = store.update_conversation(
            payload["conversation_id"],
            payload["user_id"],
            title=payload.get("title"),
            system_prompt=payload.get("system_prompt"),
            model_checkpoint=payload.get("model_checkpoint"),
        )
        if not conv:
            raise ValueError("Conversation not found.")
        return {"conversation": conv}

    if action == "delete_conversation":
        ok = store.delete_conversation(payload["conversation_id"], payload["user_id"])
        return {"deleted": ok}

    if action == "edit_message":
        conv = store.get_conversation(payload["conversation_id"], payload["user_id"])
        if not conv:
            raise ValueError("Conversation not found.")
        ok = store.update_message_content(payload["message_id"], conv["id"], payload["content"])
        if payload.get("truncate_after"):
            store.delete_messages_after(conv["id"], payload["message_id"])
        return {"updated": ok}

    # --- Models & Checkpoints ---
    if action == "list_models":
        if role != "admin":
            published_ckpt, published_tok = _resolve_published_checkpoint(artifacts, store)
            production_version = next(
                (item for item in store.list_model_versions() if item.get("status") == "production"),
                None,
            )
            public_checkpoints = []
            if published_ckpt:
                run_dir = Path(published_ckpt).parent.parent
                manifest_file = run_dir / "run_manifest.json"
                manifest: dict[str, Any] = {}
                if manifest_file.is_file():
                    try:
                        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                    except Exception:
                        manifest = {}
                public_checkpoints.append({
                    "path": published_ckpt,
                    "tokenizer_path": published_tok,
                    "job_id": run_dir.name,
                    "model_name": str((production_version or {}).get("model_name") or manifest.get("model_name") or "NOVA AI"),
                    "step": int((production_version or {}).get("step") or manifest.get("steps_completed", 0)),
                    "latest_loss": (production_version or {}).get("train_loss", manifest.get("latest_loss")),
                    "size_kb": round(Path(published_ckpt).stat().st_size / 1024.0, 1),
                    "status": "production",
                })
            return {
                "configs": [],
                "checkpoints": public_checkpoints,
                "datasets": {},
                "dataset_catalog": [],
                "versions": [production_version] if production_version else [],
                "settings": {
                    "production_checkpoint": published_ckpt,
                    "active_checkpoint": published_ckpt,
                    "active_tokenizer": published_tok,
                },
            }

        model_configs = []
        for p in sorted((root / "configs" / "model").glob("*.json")):
            cfg = load_model_config(p)
            model_configs.append({"file": str(p.relative_to(root)), **cfg.to_dict()})

        checkpoints: list[dict[str, Any]] = []
        runs_dir = artifacts / "runs"
        if runs_dir.exists():
            for ckpt_file in sorted(runs_dir.rglob("*.nvckpt.json")) + sorted(runs_dir.rglob("*.pt")):
                if ckpt_file.name.startswith("latest"):
                    run_dir = ckpt_file.parent.parent
                    tok_file = run_dir / "tokenizer.json"
                    manifest_file = run_dir / "run_manifest.json"
                    run_id = run_dir.name
                    job = store.get_training_job(run_id)
                    manifest: dict[str, Any] = {}
                    if manifest_file.exists():
                        try:
                            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                        except Exception:
                            manifest = {}
                    model_label = (
                        job["model_name"]
                        if job
                        else (
                            f"{manifest['model_name']} ({manifest['dataset_id']})"
                            if manifest.get("model_name")
                            else run_id
                        )
                    )
                    checkpoints.append(
                        {
                            "path": str(ckpt_file),
                            "tokenizer_path": str(tok_file) if tok_file.exists() else "",
                            "job_id": run_id,
                            "model_name": model_label,
                            "step": job["current_step"] if job else int(manifest.get("steps_completed", 0)),
                            "latest_loss": job["latest_loss"] if job else manifest.get("latest_loss"),
                            "size_kb": round(ckpt_file.stat().st_size / 1024.0, 1),
                        }
                    )

        from nova_core.data.registry import DatasetRegistry
        from nova_core.hardware.probe import probe_hardware
        from nova_core.ops.scheduler import sync_model_versions_from_disk

        ds_reg = DatasetRegistry(root, store)
        catalog = ds_reg.list_datasets()
        merged_datasets = dict(STARTER_DATASETS)
        for rec in catalog:
            if rec["id"] not in merged_datasets:
                merged_datasets[rec["id"]] = {
                    "name": rec["name"],
                    "license": rec["license"],
                    "domain": rec.get("language", "custom"),
                    "examples": rec["record_count"],
                    "file": rec["file_path"],
                    "description": f"{rec['source']} ({rec['version']})",
                }

        versions = sync_model_versions_from_disk(artifacts, store)
        settings = store.get_system_settings()
        return {
            "configs": model_configs,
            "checkpoints": checkpoints,
            "datasets": merged_datasets,
            "dataset_catalog": catalog,
            "versions": versions,
            "hardware": probe_hardware(root),
            "settings": settings,
        }

    if action == "select_checkpoint":
        require_admin()
        if any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV")):
            raise ValueError("Direct checkpoint selection is disabled in production. Run evaluation and use the gated promotion action.")
        ckpt = resolve_checkpoint_path(str(payload.get("checkpoint_path", "")))
        run_dir = ckpt.parent.parent.resolve()
        tok_raw = str(payload.get("tokenizer_path", "")).strip()
        tok_path = ""
        if tok_raw:
            tok = Path(tok_raw).expanduser().resolve()
            try:
                tok.relative_to(run_dir)
            except ValueError as exc:
                raise ValueError("Tokenizer must be inside the checkpoint's run directory.") from exc
            if not tok.is_file() or tok.name != "tokenizer.json":
                raise ValueError("Tokenizer file is missing or invalid.")
            tok_path = str(tok)
        else:
            default_tok = run_dir / "tokenizer.json"
            tok_path = str(default_tok) if default_tok.is_file() else ""
        settings = store.update_system_settings(
            {"active_checkpoint": str(ckpt), "active_tokenizer": tok_path}
        )
        return {"settings": settings}

    # --- Training Jobs ---
    if action == "list_training_jobs":
        require_admin()
        jobs = store.list_training_jobs()
        seen_ids = {j["id"] for j in jobs}
        runs_dir = artifacts / "runs"
        if runs_dir.exists():
            for manifest_file in sorted(runs_dir.glob("*/run_manifest.json"), reverse=True):
                try:
                    m = json.loads(manifest_file.read_text(encoding="utf-8"))
                except Exception:
                    continue
                rid = str(m.get("run_id", manifest_file.parent.name))
                if rid in seen_ids:
                    continue
                jobs.append(
                    {
                        "id": rid,
                        "user_id": "curriculum",
                        "run_name": f"Stage {m.get('stage', '?')} · {m.get('model_name', rid)}",
                        "model_name": m.get("model_name", "nova"),
                        "dataset_id": m.get("dataset_id", ""),
                        "status": "completed",
                        "backend": m.get("backend", "pure"),
                        "config": {},
                        "checkpoint_path": m.get("checkpoint_path", ""),
                        "tokenizer_path": m.get("tokenizer_path", ""),
                        "current_step": int(m.get("steps_completed", 0)),
                        "max_steps": int(m.get("steps_completed", 0)),
                        "latest_loss": m.get("latest_loss"),
                        "latest_val_loss": m.get("latest_val_loss"),
                        "error_message": "",
                        "created_at": "",
                        "updated_at": "",
                    }
                )
        return {"jobs": jobs}

    if action == "get_training_job":
        require_admin()
        job = store.get_training_job(payload["job_id"])
        if not job:
            manifest_file = artifacts / "runs" / payload["job_id"] / "run_manifest.json"
            ckpt_file = artifacts / "runs" / payload["job_id"] / "checkpoints" / "latest.nvckpt.json"
            if manifest_file.exists():
                m = json.loads(manifest_file.read_text(encoding="utf-8"))
                metrics: list[dict[str, Any]] = []
                if ckpt_file.exists():
                    try:
                        ckpt_blob = json.loads(ckpt_file.read_text(encoding="utf-8"))
                        metrics = ckpt_blob.get("metadata", {}).get("history", [])
                    except Exception:
                        metrics = []
                job = {
                    "id": payload["job_id"],
                    "user_id": "curriculum",
                    "run_name": f"Stage {m.get('stage', '?')} · {m.get('model_name', '')}",
                    "model_name": m.get("model_name", "nova"),
                    "dataset_id": m.get("dataset_id", ""),
                    "status": "completed",
                    "backend": m.get("backend", "pure"),
                    "config": {},
                    "checkpoint_path": m.get("checkpoint_path", ""),
                    "tokenizer_path": m.get("tokenizer_path", ""),
                    "current_step": int(m.get("steps_completed", 0)),
                    "max_steps": int(m.get("steps_completed", 0)),
                    "latest_loss": m.get("latest_loss"),
                    "latest_val_loss": m.get("latest_val_loss"),
                    "error_message": "",
                    "metrics": metrics,
                    "created_at": "",
                    "updated_at": "",
                }
        if not job:
            raise ValueError("Training job not found.")
        if job.get("user_id") not in {user_id, "curriculum"} and role != "admin":
            raise ValueError("Forbidden: this training job belongs to another user.")
        return {"job": job}

    if action == "create_training_job":
        require_admin()
        dataset_id = str(payload.get("dataset_id", "nova_core_foundations"))
        if dataset_id not in STARTER_DATASETS:
            dataset_record = store.get_dataset_record(dataset_id)
            if not dataset_record or not dataset_record.get("training_eligible"):
                raise ValueError("Dataset is missing, not approved for training, or unavailable.")
            dataset_owner = dataset_record.get("created_by")
            dataset_owner_id = dataset_owner
            if dataset_owner and dataset_owner != user_id:
                raise ValueError("Only the dataset owner may use this custom dataset for training.")
            if not dataset_owner and role != "admin":
                raise ValueError("Only an administrator may use system-owned custom datasets.")
        m_cfg = ModelConfig(**payload["model_config"])
        t_cfg = TrainConfig(**payload["train_config"])
        t_cfg.validate_against_model(m_cfg)
        backend = str(payload.get("backend", "auto"))
        if backend not in {"auto", "torch", "pure"}:
            raise ValueError("Training backend must be one of: auto, torch, pure.")
        from nova_core.hardware.probe import assess_training_feasibility

        feasibility = assess_training_feasibility(m_cfg, t_cfg)
        if not feasibility["feasible"]:
            details = "; ".join(feasibility.get("warnings", []))
            raise ValueError(
                "Training job rejected because it exceeds detected hardware capacity. "
                + details
            )
        max_steps = int(os.environ.get("NOVA_MAX_TRAINING_STEPS", "10000"))
        if t_cfg.max_steps > max_steps:
            raise ValueError(
                f"Training request exceeds NOVA_MAX_TRAINING_STEPS ({max_steps:,})."
            )
        job = store.create_training_job(
            user_id=payload["user_id"],
            run_name=t_cfg.run_name,
            model_name=m_cfg.model_name,
            dataset_id=dataset_id,
            backend=backend,
            config={"model": m_cfg.to_dict(), "train": t_cfg.to_dict()},
            max_steps=t_cfg.max_steps,
            max_active_jobs=(
                int(os.environ.get("NOVA_MAX_ACTIVE_TRAINING_JOBS", "1"))
                if any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV"))
                else None
            ),
        )
        store.log_audit(payload["user_id"], "train:create", job["id"], "ok", {"model": m_cfg.model_name})
        return {"job": job}

    if action == "control_training_job":
        require_admin()
        job_id = payload["job_id"]
        signal = payload["signal"]  # paused | stopped | running
        job = store.get_training_job(job_id)
        if not job:
            raise ValueError("Training job not found.")
        if job["user_id"] != payload["user_id"] and payload.get("role") != "admin":
            raise ValueError("Forbidden.")
        updated = store.update_training_job(job_id, status=signal)
        return {"job": updated}

    # --- Memory & Knowledge Base ---
    if action == "list_memories":
        return {"memories": store.list_memories(payload["user_id"], payload.get("scope"))}

    if action == "add_memory":
        mem = memory.store_memory(
            user_id=payload["user_id"],
            content=payload["content"],
            scope=payload.get("scope", "long_term"),
            tags=payload.get("tags", []),
        )
        return {"memory": mem}

    if action == "delete_memory":
        return {"deleted": store.delete_memory(payload["memory_id"], payload["user_id"])}

    if action == "list_knowledge":
        chunks = store.list_knowledge_chunks(payload["user_id"])
        sources_map = {s["document_name"]: s for s in store.list_knowledge_sources(payload["user_id"])}
        docs: dict[str, dict[str, Any]] = {}
        for ch in chunks:
            name = ch["document_name"]
            if name not in docs:
                src = sources_map.get(name, {})
                docs[name] = {
                    "document_name": name,
                    "chunk_count": 0,
                    "preview": ch["content"][:180],
                    "created_at": ch["created_at"],
                    "url": src.get("url", ""),
                    "domain": src.get("domain", "local"),
                    "reliability": src.get("reliability", "user_approved"),
                    "published_at": src.get("published_at", ""),
                    "fetched_at": src.get("fetched_at", ch["created_at"]),
                }
            docs[name]["chunk_count"] += 1
        return {"documents": list(docs.values()), "sources": list(sources_map.values())}

    if action == "index_knowledge":
        res = memory.index_document(
            user_id=payload["user_id"],
            document_name=payload["document_name"],
            content=payload["content"],
        )
        return res

    if action == "delete_knowledge":
        cnt = store.delete_knowledge_document(payload["user_id"], payload["document_name"])
        store.delete_knowledge_source(payload["user_id"], payload["document_name"])
        return {"deleted_chunks": cnt}

    if action == "search_memory":
        return memory.retrieve_relevant(payload["user_id"], payload.get("query", ""), top_k=6)

    # --- Hardware, Dataset Ingestion, Fine-Tuning, Web Knowledge, Eval, Registry & Scheduler ---
    if action == "probe_hardware":
        from nova_core.hardware.probe import probe_hardware

        return {"hardware": probe_hardware(root)}

    if action == "check_training_feasibility":
        require_admin()
        from nova_core.hardware.probe import assess_training_feasibility

        m_cfg = ModelConfig(**payload["model_config"])
        t_cfg = TrainConfig(**payload["train_config"])
        return assess_training_feasibility(m_cfg, t_cfg)

    if action == "list_dataset_catalog":
        require_admin()
        from nova_core.data.registry import DatasetRegistry

        datasets = DatasetRegistry(root, store).list_datasets()
        if role == "admin":
            return {"datasets": datasets}
        return {
            "datasets": [
                item for item in datasets
                if not item.get("created_by") or item.get("created_by") == user_id
            ]
        }

    if action == "ingest_dataset_texts":
        require_admin()
        from nova_core.data.registry import DatasetRegistry

        raw_texts = payload.get("texts")
        if raw_texts is None and isinstance(payload.get("raw_content"), str):
            raw_content = payload["raw_content"]
            parsed_lines: list[str] = []
            for line in raw_content.splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.startswith("{"):
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict) and obj.get("text"):
                            parsed_lines.append(str(obj["text"]))
                            continue
                        if isinstance(obj, dict) and obj.get("question") and obj.get("answer"):
                            parsed_lines.append(f"<|user|>{obj['question']}<|eos|><|assistant|>{obj['answer']}<|eos|>")
                            continue
                    except Exception:
                        pass
                parsed_lines.append(s)
            raw_texts = parsed_lines
        rec = DatasetRegistry(root, store).ingest_texts(
            dataset_id=payload["dataset_id"],
            name=payload.get("name", payload["dataset_id"]),
            raw_texts=list(raw_texts or []),
            source=payload.get("source", "User Uploaded Dataset"),
            license_name=payload.get("license", "User-Owned"),
            user_id=payload.get("user_id"),
        )
        return {"dataset": rec}

    if action == "ingest_dataset_url":
        require_admin()
        from nova_core.data.registry import DatasetRegistry

        rec = DatasetRegistry(root, store).ingest_from_permitted_url(
            dataset_id=payload["dataset_id"],
            name=payload.get("name", payload["dataset_id"]),
            url=payload["url"],
            license_name=payload["license"],
            user_id=payload.get("user_id"),
            max_records=int(payload.get("max_records", 150)),
        )
        return {"dataset": rec}

    if action == "preview_dataset":
        require_admin()
        from nova_core.data.registry import DatasetRegistry

        record = store.get_dataset_record(payload["dataset_id"])
        if not record:
            raise ValueError("Dataset not found.")
        owner_id = record.get("created_by")
        if owner_id and owner_id != user_id and role != "admin":
            raise ValueError("You do not have permission to preview this dataset.")
        return DatasetRegistry(root, store).preview_dataset(
            payload["dataset_id"], limit=int(payload.get("limit", 12))
        )

    if action == "delete_dataset":
        require_admin()
        from nova_core.data.registry import DatasetRegistry

        ok = DatasetRegistry(root, store).delete_custom_dataset(
            payload["dataset_id"],
            user_id=payload.get("user_id"),
            role=payload.get("role", "user"),
        )
        return {"deleted": ok}

    if action == "run_sft_finetune":
        require_admin()
        from nova_core.train.finetune import run_sft_finetune

        dataset_id = str(payload.get("dataset_id", "nova_chatgpt_omni_curriculum"))
        dataset_owner_id = None
        if dataset_id not in STARTER_DATASETS:
            dataset_record = store.get_dataset_record(dataset_id)
            if not dataset_record or not dataset_record.get("training_eligible"):
                raise ValueError("Dataset is missing, not approved for training, or unavailable.")
            dataset_owner = dataset_record.get("created_by")
            if dataset_owner and dataset_owner != user_id:
                raise ValueError("Only the dataset owner may use this custom dataset for fine-tuning.")
            if not dataset_owner and role != "admin":
                raise ValueError("Only an administrator may use system-owned custom datasets.")

        base_ckpt_raw = str(payload.get("base_checkpoint") or _resolve_active_checkpoint(artifacts, store)[0])
        if not base_ckpt_raw:
            raise ValueError("No valid base checkpoint found for fine-tuning.")
        base_ckpt_path = resolve_checkpoint_path(base_ckpt_raw)
        active_checkpoint = str(store.get_system_settings().get("active_checkpoint") or "")
        owned_checkpoints = {
            str(Path(job.get("checkpoint_path", "")).resolve())
            for job in store.list_training_jobs(user_id)
            if job.get("checkpoint_path")
        }
        if (
            str(base_ckpt_path) != (str(Path(active_checkpoint).resolve()) if active_checkpoint else "")
            and str(base_ckpt_path) not in owned_checkpoints
            and role != "admin"
        ):
            raise ValueError("You may only fine-tune your own checkpoint or the active shared model.")

        run_dir = base_ckpt_path.parent.parent.resolve()
        tok_raw = str(payload.get("tokenizer_path") or (run_dir / "tokenizer.json"))
        tok_path = Path(tok_raw).expanduser().resolve()
        try:
            tok_path.relative_to(run_dir)
        except ValueError as exc:
            raise ValueError("Tokenizer must be inside the selected checkpoint's model run directory.") from exc
        if not tok_path.is_file():
            raise ValueError("Tokenizer file does not exist.")

        run_id = str(payload.get("run_name") or f"sft_{int(__import__('time').time())}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", run_id):
            raise ValueError("Fine-tuning run name must be 1-64 letters, digits, underscores, or hyphens.")
        runs_root = (artifacts / "runs").resolve()
        out_dir = (runs_root / run_id).resolve()
        try:
            out_dir.relative_to(runs_root)
        except ValueError as exc:
            raise ValueError("Fine-tuning output path must stay inside managed model runs.") from exc
        if out_dir.exists():
            raise ValueError("A model run with this name already exists.")
        summary = run_sft_finetune(
            base_checkpoint=str(base_ckpt_path),
            tokenizer_path=str(tok_path),
            dataset_id=dataset_id,
            output_dir=out_dir,
            steps=min(max(int(payload.get("steps", 6)), 1), 100),
            learning_rate=float(payload.get("learning_rate", 0.003)),
            use_lora=bool(payload.get("use_lora", True)),
            lora_rank=int(payload.get("lora_rank", 4)),
        )
        manifest = {
            "run_id": run_id,
            "model_name": f"{summary['model_name']}-sft",
            "stage": "SFT",
            "dataset_id": dataset_id,
            "created_by": user_id,
            "dataset_owner_id": dataset_owner_id,
            "training_eligible": True,
            "steps_completed": summary["cumulative_step"],
            "latest_loss": summary["latest_loss"],
            "latest_val_loss": summary["latest_val_loss"],
            "checkpoint_path": summary["latest_checkpoint"],
            "tokenizer_path": summary["tokenizer_path"],
            "train_type": summary["train_type"],
            "backend": "pure",
        }
        (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        store.upsert_model_version(
            {
                "model_name": manifest["model_name"],
                "checkpoint_path": summary["latest_checkpoint"],
                "tokenizer_path": summary["tokenizer_path"],
                "train_type": summary["train_type"],
                "step": summary["cumulative_step"],
                "train_loss": summary["latest_loss"],
                "status": "candidate",
            }
        )
        store.log_audit(payload["user_id"], "train:sft", run_id, "ok", {"loss": summary["latest_loss"]})
        return {"summary": summary}

    if action == "submit_feedback":
        fb = store.add_feedback(
            user_id=payload["user_id"],
            conversation_id=payload.get("conversation_id", ""),
            message_id=payload.get("message_id", ""),
            prompt_text=payload.get("prompt_text", ""),
            response_text=payload.get("response_text", ""),
            rating=payload.get("rating", "helpful"),
            corrected_answer=payload.get("corrected_answer", ""),
            consent_for_training=bool(payload.get("consent_for_training", False)),
            status="approved" if payload.get("consent_for_training") else "logged_only",
        )
        return {"feedback": fb}

    if action == "list_feedback":
        return {"feedback": store.list_feedback(user_id=payload.get("user_id"))}

    if action == "run_feedback_tuning":
        require_admin()
        require_admin()
        from nova_core.train.finetune import run_preference_tuning

        base_ckpt, base_tok = _resolve_active_checkpoint(artifacts, store)
        if not base_ckpt:
            raise ValueError("No active base checkpoint available.")
        run_id = f"pref_{int(__import__('time').time())}"
        out_dir = artifacts / "runs" / run_id
        summary = run_preference_tuning(
            store=store,
            base_checkpoint=base_ckpt,
            tokenizer_path=base_tok,
            output_dir=out_dir,
            steps=min(max(int(payload.get("steps", 5)), 1), 40),
        )
        store.upsert_model_version(
            {
                "model_name": f"{summary['model_name']}-pref",
                "checkpoint_path": summary["latest_checkpoint"],
                "tokenizer_path": summary["tokenizer_path"],
                "train_type": summary["train_type"],
                "step": summary["cumulative_step"],
                "train_loss": summary["latest_loss"],
                "status": "candidate",
            }
        )
        return {"summary": summary}

    if action == "ingest_knowledge_url":
        from nova_core.knowledge.acquisition import KnowledgeAcquisitionEngine

        res = KnowledgeAcquisitionEngine(store, memory).ingest_url(
            user_id=payload["user_id"],
            url=payload["url"],
            document_name=payload.get("document_name"),
            refresh_interval_hours=int(payload.get("refresh_interval_hours", 24)),
        )
        return res

    if action == "refresh_knowledge_sources":
        from nova_core.knowledge.acquisition import KnowledgeAcquisitionEngine

        return KnowledgeAcquisitionEngine(store, memory).refresh_due_sources(payload["user_id"])

    if action == "import_peft_evaluation_report":
        require_admin()
        from nova_core.ops.peft_lifecycle import import_peft_evaluation_report

        report = import_peft_evaluation_report(
            store=store,
            artifacts_dir=artifacts,
            candidate_dir=str(payload.get("candidate_dir") or ""),
            results_dir=str(payload.get("results_dir") or ""),
            model_label=str(payload.get("model_label") or ""),
            user_id=user_id,
        )
        return {"report": report}

    if action == "approve_peft_evaluation_report":
        require_admin()
        from nova_core.ops.peft_lifecycle import approve_peft_evaluation_report

        report = approve_peft_evaluation_report(
            store=store,
            artifacts_dir=artifacts,
            report_id=str(payload.get("report_id") or ""),
            user_id=user_id,
            reviewed_question_ids=list(payload.get("reviewed_question_ids") or []),
            human_review_passed=payload.get("human_review_passed") is True,
            human_review_notes=str(payload.get("human_review_notes") or ""),
            dataset_license_review_passed=payload.get("dataset_license_review_passed") is True,
            base_model_license_review_passed=payload.get("base_model_license_review_passed") is True,
            license_review_notes=str(payload.get("license_review_notes") or ""),
        )
        return {"report": report}

    if action == "run_evaluation":
        require_admin()
        from nova_core.eval.evaluator import run_evaluation

        ckpt_path = str(payload.get("checkpoint_path") or _resolve_active_checkpoint(artifacts, store)[0])
        if not ckpt_path:
            raise ValueError("No checkpoint specified or active for evaluation.")
        safe_ckpt = resolve_checkpoint_path(ckpt_path)
        rep = run_evaluation(
            store=store,
            checkpoint_path=safe_ckpt,
            tokenizer_path=payload.get("tokenizer_path"),
            user_id=payload.get("user_id"),
            artifacts_dir=artifacts,
        )
        return {"report": rep}

    if action == "list_evaluations":
        require_admin()
        from nova_core.ops.scheduler import sync_model_versions_from_disk

        sync_model_versions_from_disk(artifacts, store)
        require_admin_if_needed = role == "admin"
        return {
            "reports": store.list_evaluation_reports(limit=30, user_id=None if require_admin_if_needed else user_id),
            "versions": store.list_model_versions(),
        }

    if action == "compare_evaluations":
        require_admin()
        from nova_core.eval.evaluator import compare_evaluation_reports

        rep_a = store.get_evaluation_report(payload["baseline_report_id"])
        rep_b = store.get_evaluation_report(payload["candidate_report_id"])
        if not rep_a or not rep_b:
            raise ValueError("Both baseline and candidate evaluation reports are required.")
        if role != "admin" and (
            rep_a.get("user_id") != user_id or rep_b.get("user_id") != user_id
        ):
            raise ValueError("Forbidden: evaluation reports belong to another user.")
        return {"comparison": compare_evaluation_reports(rep_a, rep_b)}

    if action == "promote_model_version":
        require_admin()
        from nova_core.ops.scheduler import promote_with_gate

        return promote_with_gate(
            store=store,
            checkpoint_path=payload["checkpoint_path"],
            user_id=payload["user_id"],
            artifacts_dir=artifacts,
            force_eval=bool(payload.get("auto_eval", True)),
        )

    if action == "rollback_model_version":
        require_admin()
        rolled = store.rollback_production_model()
        store.log_audit(payload["user_id"], "model:rollback", rolled["checkpoint_path"], "ok", {})
        return {"production": rolled}

    if action == "list_scheduled_tasks":
        return {"tasks": store.list_scheduled_tasks(payload["user_id"])}

    if action == "create_scheduled_task":
        scheduled_tool = str(payload.get("tool_name", "continuous_learning_cycle"))
        if scheduled_tool == "continuous_learning_cycle":
            require_admin()
        task = store.create_scheduled_task(
            user_id=payload["user_id"],
            name=payload.get("name", "Daily Knowledge & Eval Cycle"),
            interval_label=payload.get("interval", "daily"),
            tool_name=scheduled_tool,
            tool_args=dict(payload.get("tool_args", {})),
        )
        return {"task": task}

    if action == "run_scheduled_cycle":
        require_admin()
        from nova_core.ops.scheduler import run_scheduled_maintenance_cycle

        return run_scheduled_maintenance_cycle(
            user_id=payload["user_id"],
            store=store,
            memory=memory,
            artifacts_dir=artifacts,
            run_feedback_sft=bool(payload.get("run_feedback_sft", True)),
            run_eval_on_candidate=bool(payload.get("run_eval", True)),
        )

    if action == "run_due_scheduled_tasks":
        from nova_core.ops.scheduler import run_due_scheduled_tasks

        return run_due_scheduled_tasks(
            store=store,
            memory=memory,
            artifacts_dir=artifacts,
        )

    # --- Tools & Workspace ---
    if action == "list_tools":
        return {"tools": tools.list_tools()}

    if action == "execute_tool":
        return tools.execute(
            name=payload["tool_name"],
            user_id=payload["user_id"],
            args=payload.get("args", {}),
            approved_destructive=bool(payload.get("approved_destructive", False)),
        )

    # --- Autonomous Agent ---
    if action == "list_agent_tasks":
        return {"tasks": store.list_agent_tasks(payload["user_id"])}

    if action == "run_agent_task":
        task = agent.run_task(
            user_id=payload["user_id"],
            goal=payload["goal"],
        )
        return {"task": task}

    if action == "approve_agent_task":
        task = agent.resume_after_approval(
            task_id=payload["task_id"],
            user_id=payload["user_id"],
            approve=bool(payload.get("approve", False)),
        )
        return {"task": task}

    # --- System & Admin ---
    if action == "get_settings":
        settings = store.get_system_settings()
        if role == "admin":
            _resolve_active_checkpoint(artifacts, store)
            return {"settings": store.get_system_settings()}
        published_ckpt, published_tok = _resolve_published_checkpoint(artifacts, store)
        return {
            "settings": {
                "deployment_mode": settings.get("deployment_mode", "local"),
                "active_checkpoint": published_ckpt,
                "active_tokenizer": published_tok,
                "production_checkpoint": published_ckpt,
                "remote_inference_url": "",
                "sandbox_timeout_sec": settings.get("sandbox_timeout_sec", 8),
                "allow_web_research": settings.get("allow_web_research", True),
            }
        }

    if action == "update_settings":
        if payload.get("role") != "admin":
            raise ValueError("Admin role required to update system settings.")
        updates = dict(payload.get("updates", {}))
        protected_model_keys = {"active_checkpoint", "active_tokenizer", "production_checkpoint"}
        if protected_model_keys.intersection(updates):
            raise ValueError("Model checkpoint pointers can only be changed through the model activation or evaluation-gated publishing workflow.")
        settings = store.update_system_settings(updates)
        store.log_audit(payload["user_id"], "settings:update", "system", "ok", payload.get("updates", {}))
        return {"settings": settings}

    if action == "admin_overview":
        if payload.get("role") != "admin":
            raise ValueError("Admin role required.")
        return {
            "users": store.list_users(),
            "jobs": store.list_training_jobs(),
            "audit_logs": store.list_audit_logs(100),
            "settings": store.get_system_settings(),
        }

    raise ValueError(f"Unknown RPC action: {action}")


def run_training_worker(job_id: str, resume: bool = False, repo_root: str | None = None) -> int:
    """Long-running background Python training worker updating nova.db per step."""
    root, artifacts, store, _memory, _tools, _agent = _paths(repo_root)
    job = store.get_training_job(job_id)
    if not job:
        print(f"Job not found: {job_id}", file=sys.stderr)
        return 1

    cfg_blob = job["config"]
    m_cfg = ModelConfig(**cfg_blob["model"])
    t_cfg = TrainConfig(**cfg_blob["train"])
    run_dir = artifacts / "runs" / job_id
    dataset_record = store.get_dataset_record(job["dataset_id"])
    dataset_owner_id = dataset_record.get("created_by") if dataset_record else None

    store.update_training_job(job_id, status="running", error_message="")

    def check_signal() -> str | None:
        fresh = store.get_training_job(job_id)
        if not fresh:
            return "stopped"
        if fresh["status"] in {"paused", "stopped"}:
            return str(fresh["status"])
        return None

    def on_step(metric: dict[str, Any]) -> None:
        store.append_training_metric(job_id, metric)
        store.update_training_job(
            job_id,
            current_step=metric["step"],
            latest_loss=metric["train_loss"],
            latest_val_loss=metric.get("val_loss"),
        )

    try:
        engine = TrainingEngine(m_cfg, t_cfg, output_dir=run_dir, backend=job["backend"])
        resume_ckpt = job["checkpoint_path"] if (resume and job["checkpoint_path"]) else None
        summary = engine.run(
            dataset_id=job["dataset_id"],
            resume_checkpoint=resume_ckpt,
            should_stop=check_signal,
            on_step=on_step,
        )
        manifest = {
            "run_id": job_id,
            "model_name": m_cfg.model_name,
            "dataset_id": job["dataset_id"],
            "created_by": job["user_id"],
            "dataset_owner_id": dataset_owner_id,
            "training_eligible": bool(dataset_record.get("training_eligible", True)) if dataset_record else True,
            "steps_completed": summary.get("steps_completed", 0),
            "latest_loss": summary.get("latest_loss"),
            "latest_val_loss": summary.get("latest_val_loss"),
            "checkpoint_path": summary.get("latest_checkpoint", ""),
            "tokenizer_path": summary.get("tokenizer_path", ""),
            "train_type": summary.get("train_type", "pretrain"),
            "backend": job["backend"],
        }
        (run_dir / "run_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        store.update_training_job(
            job_id,
            status=summary["status"],
            checkpoint_path=summary["latest_checkpoint"],
            tokenizer_path=summary["tokenizer_path"],
            current_step=summary["steps_completed"],
        )
        # Automatically activate the newly trained checkpoint if none is active yet
        settings = store.get_system_settings()
        owner = store.get_user_by_id(job["user_id"])
        if (
            not settings.get("active_checkpoint")
            and owner
            and owner.get("role") == "admin"
            and not any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV"))
        ):
            store.update_system_settings(
                {
                    "active_checkpoint": summary["latest_checkpoint"],
                    "active_tokenizer": summary["tokenizer_path"],
                }
            )
        return 0
    except Exception as exc:
        store.update_training_job(job_id, status="failed", error_message=str(exc))
        return 1


def _resolve_active_checkpoint(artifacts: Path, store: NovaStore) -> tuple[str, str]:
    settings = store.get_system_settings()
    ckpt = settings.get("active_checkpoint") or ""
    tok = settings.get("active_tokenizer") or ""
    if ckpt and Path(ckpt).exists():
        return ckpt, tok
    if any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV")):
        # Production models are activated only through the administrator-gated promotion flow.
        return "", ""
    runs_dir = artifacts / "runs"
    if runs_dir.exists():
        candidates = sorted(
            list(runs_dir.glob("curriculum_*_stage7_omni/checkpoints/latest.nvckpt.json"))
            + list(runs_dir.glob("curriculum_*_stage5_unified/checkpoints/latest.nvckpt.json"))
            + list(runs_dir.glob("*/checkpoints/latest.nvckpt.json")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for cand in candidates:
            if cand.exists():
                cand_tok = cand.parent.parent / "tokenizer.json"
                resolved_ckpt = str(cand)
                resolved_tok = str(cand_tok) if cand_tok.exists() else ""
                store.update_system_settings(
                    {"active_checkpoint": resolved_ckpt, "active_tokenizer": resolved_tok}
                )
                return resolved_ckpt, resolved_tok
    return "", ""


def _resolve_published_checkpoint(artifacts: Path, store: NovaStore) -> tuple[str, str]:
    """Resolve only the administrator-published production model for end-user inference."""
    settings = store.get_system_settings()
    production_path = str(settings.get("production_checkpoint") or "")
    versions = store.list_model_versions()
    production_version = next(
        (item for item in versions if item.get("status") == "production"),
        None,
    )
    if not production_path:
        return "", ""
    if not production_version:
        raise ValueError("Production pointer exists without a registered published model; contact an administrator.")
    registered_path = str(production_version.get("checkpoint_path") or "")
    if production_path and production_path != registered_path:
        raise ValueError("Published model registry and production pointer disagree; contact an administrator.")
    production_path = registered_path

    if not production_path:
        return "", ""

    runs_root = (artifacts / "runs").resolve()
    checkpoint = Path(production_path).expanduser().resolve()
    try:
        checkpoint.relative_to(runs_root)
    except ValueError as exc:
        raise ValueError("Published checkpoint is outside NOVA's managed model registry.") from exc
    if not checkpoint.is_file():
        raise ValueError("The published NOVA model checkpoint is missing.")
    release_dir = checkpoint.parent.parent.resolve()
    if not release_dir.name.startswith("published_"):
        raise ValueError("The production model must be an immutable published release; republish this candidate.")
    release_manifest_path = release_dir / "run_manifest.json"
    try:
        release_manifest = json.loads(release_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Published model release manifest is missing or invalid.") from exc
    if release_manifest.get("immutable_release") is not True:
        raise ValueError("The production model release is not marked immutable; republish this candidate.")

    version = next(
        (item for item in versions if str(Path(item.get("checkpoint_path", "")).resolve()) == str(checkpoint)),
        {},
    )
    tokenizer = str(version.get("tokenizer_path") or "")
    if not tokenizer:
        tokenizer = str(checkpoint.parent.parent / "tokenizer.json")
    tokenizer_path = Path(tokenizer).expanduser().resolve()
    try:
        tokenizer_path.relative_to(checkpoint.parent.parent.resolve())
    except ValueError as exc:
        raise ValueError("Published tokenizer must be inside its model run directory.") from exc
    is_peft_release = release_manifest.get("model_format") == "huggingface_peft"
    if is_peft_release:
        if checkpoint.name != "adapter_config.json" or not tokenizer_path.is_dir():
            raise ValueError("Published PEFT adapter or tokenizer directory is missing.")
    elif not tokenizer_path.is_file():
        raise ValueError("The published NOVA model tokenizer is missing.")
    return str(checkpoint), str(tokenizer_path)


def stream_chat_worker(payload: dict[str, Any], repo_root: str | None = None) -> int:
    """Execute genuine NOVA chat inference (with memory retrieval & optional tool assist), emitting NDJSON events."""
    _root, _artifacts, store, memory, tools, _agent = _paths(repo_root)
    user_id = payload["user_id"]
    conv_id = payload["conversation_id"]
    user_message = str(payload["message"])
    attachments = payload.get("attachments", [])
    temperature = float(payload.get("temperature", 0.7))
    max_new_tokens = min(max(int(payload.get("max_new_tokens", 64)), 8), 256)
    regenerate = bool(payload.get("regenerate", False))
    use_tools = bool(payload.get("use_tools", True))
    raw_model = bool(payload.get("raw_model", False))

    conv = store.get_conversation(conv_id, user_id)
    if not conv:
        print(json.dumps({"type": "error", "error": "Conversation not found."}), flush=True)
        return 1

    # Save user message unless regenerating existing turn
    if regenerate:
        existing_msgs = store.list_messages(conv_id)
        if existing_msgs and existing_msgs[-1]["role"] == "assistant":
            store.delete_message(existing_msgs[-1]["id"], conv_id)
    else:
        msg_content = user_message
        if attachments:
            att_notes = "\n".join(
                f"[Attachment: {a.get('name', 'file')}]\n{str(a.get('content', ''))[:1500]}"
                for a in attachments
            )
            msg_content = f"{user_message}\n\n{att_notes}".strip()
        store.add_message(conv_id, "user", msg_content, attachments=attachments)
        if conv["title"] == "New Conversation" and user_message.strip():
            store.update_conversation(conv_id, user_id, title=user_message.strip()[:48])

    history = store.list_messages(conv_id)
    ctx = memory.build_context_window(
        user_id=user_id,
        messages=history,
        system_prompt=conv.get("system_prompt", ""),
    )
    print(
        json.dumps(
            {
                "type": "context",
                "retrieved_memories": ctx["retrieved_memories"],
                "retrieved_knowledge": ctx["retrieved_knowledge"],
            }
        ),
        flush=True,
    )

    try:
        ckpt_path, tok_path = _resolve_published_checkpoint(_artifacts, store)
    except ValueError as exc:
        print(json.dumps({"type": "error", "error": str(exc)}), flush=True)
        return 1
    if not ckpt_path:
        message = "NOVA AI is not available yet because an administrator has not published a model."
        print(json.dumps({"type": "error", "error": message}), flush=True)
        return 1
    if ckpt_path and Path(ckpt_path).exists():
        cand_tok = Path(ckpt_path).parent.parent / "tokenizer.json"
        if cand_tok.exists():
            tok_path = str(cand_tok)

    # Read lightweight step metadata without parsing a multi-MB checkpoint unless raw generation runs
    trained_steps = 0
    model_name_label = "nova"
    if ckpt_path and Path(ckpt_path).exists():
        run_dir = Path(ckpt_path).parent.parent
        manifest_file = run_dir / "run_manifest.json"
        if manifest_file.exists():
            try:
                m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
                trained_steps = int(m_data.get("steps_completed", 0))
                model_name_label = str(m_data.get("model_name", "nova"))
            except Exception:
                pass
        else:
            job = store.get_training_job(run_dir.name)
            if job:
                trained_steps = int(job.get("current_step", 0))
                model_name_label = str(job.get("model_name", "nova"))

    if not raw_model and user_message.strip():
        from nova_core.inference.assistant import synthesize_agent_response

        agent_ans = synthesize_agent_response(
            user_message=user_message,
            user_id=user_id,
            tools=tools,
            retrieved_memories=ctx["retrieved_memories"],
            retrieved_knowledge=ctx["retrieved_knowledge"],
            trained_steps=trained_steps,
            history=history,
            use_tools=use_tools,
        )
        if agent_ans is not None:
            info = {
                "provider": agent_ans["source"],
                "model_name": model_name_label,
                "trained_steps": trained_steps,
                "checkpoint_path": ckpt_path,
            }
            print(json.dumps({"type": "model_info", "info": info}), flush=True)
            print(json.dumps({"type": "delta", "text": agent_ans["text"]}), flush=True)
            saved = store.add_message(
                conv_id,
                "assistant",
                agent_ans["text"],
                metadata={"model": info},
            )
            print(json.dumps({"type": "done", "message": saved}), flush=True)
            return 0

    if not ckpt_path or not Path(ckpt_path).exists():
        msg = "The published NOVA model checkpoint is unavailable. Please contact an administrator."
        print(json.dumps({"type": "delta", "text": msg}), flush=True)
        saved = store.add_message(
            conv_id,
            "assistant",
            msg,
            metadata={"model": "none"},
        )
        print(json.dumps({"type": "done", "message": saved}), flush=True)
        return 0

    try:
        provider = load_provider_from_checkpoint(ckpt_path, tok_path or None)
        info = provider.info()
        print(json.dumps({"type": "model_info", "info": info}), flush=True)

        full_chunks: list[str] = []
        for delta in provider.stream_completion(
            ctx["prompt"],
            params=GenerationParams(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=40,
            ),
        ):
            full_chunks.append(delta)
            print(json.dumps({"type": "delta", "text": delta}), flush=True)

        final_text = "".join(full_chunks).strip()
        if not final_text:
            final_text = "(Model emitted immediate <|eos|> token; increase temperature or train additional steps.)"
            print(json.dumps({"type": "delta", "text": final_text}), flush=True)

        saved = store.add_message(
            conv_id,
            "assistant",
            final_text,
            metadata={"model": info},
        )
        print(json.dumps({"type": "done", "message": saved}), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"type": "error", "error": str(exc)}), flush=True)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nova-service")
    sub = parser.add_subparsers(dest="mode", required=True)

    rpc_cmd = sub.add_parser("rpc")
    rpc_cmd.add_argument("--action", required=True)
    rpc_cmd.add_argument("--repo-root", default=None)

    train_cmd = sub.add_parser("train_job")
    train_cmd.add_argument("--job-id", required=True)
    train_cmd.add_argument("--resume", action="store_true")
    train_cmd.add_argument("--repo-root", default=None)

    chat_cmd = sub.add_parser("chat_stream")
    chat_cmd.add_argument("--repo-root", default=None)

    args = parser.parse_args(argv)

    if args.mode == "rpc":
        raw = sys.stdin.read().strip()
        payload = json.loads(raw) if raw else {}
        try:
            result = handle_rpc(args.action, payload, repo_root=args.repo_root)
            print(json.dumps({"ok": True, "data": result}))
            return 0
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}))
            return 1

    if args.mode == "train_job":
        return run_training_worker(args.job_id, resume=args.resume, repo_root=args.repo_root)

    if args.mode == "chat_stream":
        raw = sys.stdin.read().strip()
        payload = json.loads(raw) if raw else {}
        return stream_chat_worker(payload, repo_root=args.repo_root)

    return 1


if __name__ == "__main__":
    sys.exit(main())
