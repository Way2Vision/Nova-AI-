"""Automated training & knowledge scheduler, gated promotion, and model rollback controller."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from nova_core.db.store import NovaStore
from nova_core.data.starter_corpus import STARTER_DATASETS
from nova_core.eval.evaluator import run_evaluation
from nova_core.knowledge.acquisition import KnowledgeAcquisitionEngine
from nova_core.memory.manager import MemoryManager
from nova_core.ops.peft_lifecycle import promote_peft_with_gate
from nova_core.train.finetune import prepare_preference_dataset, run_preference_tuning
from nova_core.tools.registry import ToolRegistry, user_workspace_path


def sync_model_versions_from_disk(artifacts_dir: Path, store: NovaStore) -> list[dict[str, Any]]:
    """Discover trained checkpoints on disk and register them cleanly in model_versions."""
    runs_dir = artifacts_dir / "runs"
    settings = store.get_system_settings()
    prod_ckpt = settings.get("production_checkpoint", "")
    existing_versions = {
        item["checkpoint_path"]: item for item in store.list_model_versions()
    }

    if runs_dir.exists():
        for ckpt in sorted(runs_dir.rglob("latest*.nvckpt.json")) + sorted(runs_dir.rglob("latest*.pt")):
            run_dir = ckpt.parent.parent
            tok_file = run_dir / "tokenizer.json"
            manifest_file = run_dir / "run_manifest.json"
            job = store.get_training_job(run_dir.name)
            m_name = run_dir.name
            step = 0
            loss = None
            train_type = "pretrain"
            if job:
                m_name = job["model_name"]
                step = int(job["current_step"])
                loss = job["latest_loss"]
            elif manifest_file.exists():
                try:
                    m = json.loads(manifest_file.read_text(encoding="utf-8"))
                    m_name = str(m.get("model_name", m_name))
                    step = int(m.get("steps_completed", 0))
                    loss = m.get("latest_loss")
                    train_type = str(m.get("train_type", "curriculum"))
                except Exception:
                    pass
            is_prod = str(ckpt) == prod_ckpt
            previous = existing_versions.get(str(ckpt), {})
            version_status = "production" if is_prod else (
                "candidate" if previous.get("status") == "production" else None
            )
            store.upsert_model_version(
                {
                    "model_name": m_name,
                    "checkpoint_path": str(ckpt),
                    "tokenizer_path": str(tok_file) if tok_file.exists() else "",
                    "train_type": train_type,
                    "step": step,
                    "train_loss": loss,
                    "status": version_status,
                }
            )
    if runs_dir.exists():
        for adapter_config in sorted(runs_dir.rglob("adapter_config.json")):
            if adapter_config.parent.name != "adapter":
                continue
            run_dir = adapter_config.parent.parent
            manifest_file = run_dir / "run_manifest.json"
            if not manifest_file.is_file():
                continue
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if manifest.get("model_format") != "huggingface_peft":
                continue
            if not (adapter_config.parent / "adapter_model.safetensors").is_file():
                continue
            tokenizer_dir = Path(str(manifest.get("tokenizer_path") or run_dir / "tokenizer")).resolve()
            try:
                tokenizer_dir.relative_to(run_dir.resolve())
            except ValueError:
                continue
            if not tokenizer_dir.is_dir():
                continue
            checkpoint = str(adapter_config.resolve())
            is_prod = checkpoint == str(Path(prod_ckpt).resolve()) if prod_ckpt else False
            previous = existing_versions.get(checkpoint, {})
            version_status = "production" if is_prod else (
                "candidate" if previous.get("status") == "production" else (previous.get("status") or "candidate")
            )
            store.upsert_model_version({
                "model_name": str(manifest.get("model_name", run_dir.name)),
                "checkpoint_path": checkpoint,
                "tokenizer_path": str(tokenizer_dir),
                "train_type": "qlora",
                "step": int(manifest.get("train_examples", 0)),
                "train_loss": (manifest.get("evaluation_metrics") or {}).get("eval_loss"),
                "eval_score": manifest.get("evaluation_score"),
                "eval_report_id": str(manifest.get("evaluation_report_id") or ""),
                "status": version_status,
            })
    return store.list_model_versions()


def promote_with_gate(
    *,
    store: NovaStore,
    checkpoint_path: str,
    user_id: str,
    artifacts_dir: Path,
    force_eval: bool = True,
) -> dict[str, Any]:
    """Promote candidate model ONLY if it has a passing evaluation report (never blind promotion)."""
    sync_model_versions_from_disk(artifacts_dir, store)
    versions = {v["checkpoint_path"]: v for v in store.list_model_versions()}
    ver = versions.get(checkpoint_path)
    if not ver:
        raise ValueError(f"Checkpoint not registered: {checkpoint_path}")

    candidate_run_id = Path(checkpoint_path).resolve().parent.parent.name
    candidate_job = store.get_training_job(candidate_run_id)
    if candidate_job and candidate_job.get("status") != "completed":
        raise ValueError(
            "Promotion blocked: the candidate training job must finish successfully before evaluation and publishing."
        )

    # Private user-uploaded corpora may train personal candidates but cannot
    # silently become part of the shared production model.
    run_dir = Path(checkpoint_path).resolve().parent.parent
    manifest_path = run_dir / "run_manifest.json"
    dataset_id = ""
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            dataset_id = str(manifest.get("dataset_id", ""))
        except Exception:
            manifest = {}
            dataset_id = ""
    if not dataset_id:
        for job in store.list_training_jobs():
            job_checkpoint = str(job.get("checkpoint_path", "") or "")
            if job_checkpoint and Path(job_checkpoint).resolve() == Path(checkpoint_path).resolve():
                dataset_id = str(job.get("dataset_id", ""))
                break
    if dataset_id and dataset_id not in STARTER_DATASETS:
        dataset_record = store.get_dataset_record(dataset_id)
        if not dataset_record:
            raise ValueError(
                "Promotion blocked: the candidate's custom dataset provenance is unavailable."
            )
        dataset_owner = manifest.get("dataset_owner_id") or dataset_record.get("created_by")
        if dataset_owner and dataset_owner != user_id:
            raise ValueError(
                "Promotion blocked: this candidate was trained on another user's private dataset. "
                "The dataset owner must explicitly transfer/share it before shared-model promotion."
            )

    if Path(checkpoint_path).name == "adapter_config.json":
        return promote_peft_with_gate(
            store=store,
            checkpoint_path=checkpoint_path,
            user_id=user_id,
            artifacts_dir=artifacts_dir,
        )

    report_id = ver.get("eval_report_id") or ""
    report = store.get_evaluation_report(report_id) if report_id else None
    if not report and force_eval:
        report = run_evaluation(
            store=store,
            checkpoint_path=checkpoint_path,
            tokenizer_path=ver.get("tokenizer_path") or None,
            user_id=user_id,
            artifacts_dir=artifacts_dir,
        )

    if not report or not report.get("passed_gate"):
        raise ValueError(
            "Promotion blocked: candidate model has not passed the independent evaluation gate."
        )

    # Publish an immutable snapshot. Training workers continue writing to their
    # candidate run; production inference must never observe a checkpoint changing
    # underneath active users.
    source_checkpoint = Path(checkpoint_path).resolve()
    source_run_dir = source_checkpoint.parent.parent
    source_tokenizer = Path(ver.get("tokenizer_path") or (source_run_dir / "tokenizer.json")).resolve()
    if not source_checkpoint.is_file() or not source_tokenizer.is_file():
        raise ValueError("Promotion blocked: candidate checkpoint or tokenizer is missing.")

    release_id = f"published_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    release_dir = (artifacts_dir / "runs" / release_id).resolve()
    release_checkpoints = release_dir / "checkpoints"
    release_checkpoints.mkdir(parents=True, exist_ok=False)
    release_checkpoint = release_checkpoints / source_checkpoint.name
    release_tokenizer = release_dir / "tokenizer.json"
    shutil.copy2(source_checkpoint, release_checkpoint)
    shutil.copy2(source_tokenizer, release_tokenizer)

    release_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        release_manifest = dict(manifest)
    release_manifest.update({
        "run_id": release_id,
        "release_id": release_id,
        "model_name": ver.get("model_name", "NOVA AI"),
        "dataset_id": dataset_id,
        "dataset_owner_id": manifest.get("dataset_owner_id") or (
            dataset_record.get("created_by") if dataset_id and dataset_id not in STARTER_DATASETS and dataset_record else None
        ),
        "source_checkpoint": str(source_checkpoint),
        "checkpoint_path": str(release_checkpoint),
        "tokenizer_path": str(release_tokenizer),
        "published_by": user_id,
        "evaluation_report_id": report["id"],
        "evaluation_score": report["overall_score"],
        "published_at": datetime.now(timezone.utc).isoformat(),
        "immutable_release": True,
    })
    (release_dir / "run_manifest.json").write_text(
        json.dumps(release_manifest, indent=2), encoding="utf-8"
    )
    store.upsert_model_version({
        "model_name": ver.get("model_name", "NOVA AI"),
        "checkpoint_path": str(release_checkpoint),
        "tokenizer_path": str(release_tokenizer),
        "train_type": ver.get("train_type", "pretrain"),
        "step": int(ver.get("step", 0)),
        "train_loss": ver.get("train_loss"),
        "eval_score": report["overall_score"],
        "eval_report_id": report["id"],
        "status": "candidate",
    })
    promoted = store.promote_model_version(str(release_checkpoint))
    store.log_audit(
        user_id,
        "model:promote",
        str(release_checkpoint),
        "ok",
        {
            "source_checkpoint": str(source_checkpoint),
            "eval_score": report["overall_score"],
            "report_id": report["id"],
            "release_id": release_id,
        },
    )
    return {
        "promoted": promoted,
        "evaluation": report,
        "release": {
            "id": release_id,
            "checkpoint_path": str(release_checkpoint),
            "source_checkpoint": str(source_checkpoint),
            "immutable": True,
        },
    }


def run_scheduled_maintenance_cycle(
    *,
    user_id: str,
    store: NovaStore,
    memory: MemoryManager,
    artifacts_dir: Path,
    run_feedback_sft: bool = True,
    run_eval_on_candidate: bool = True,
) -> dict[str, Any]:
    """Execute continuous knowledge refresh, feedback preference tuning (when consented data exists), and eval check."""
    acq = KnowledgeAcquisitionEngine(store, memory)
    refresh_res = acq.refresh_due_sources(user_id)

    settings = store.get_system_settings()
    base_ckpt = settings.get("active_checkpoint") or ""
    base_tok = settings.get("active_tokenizer") or ""

    sft_res: dict[str, Any] | None = None
    eval_res: dict[str, Any] | None = None

    if run_feedback_sft and base_ckpt and Path(base_ckpt).exists():
        prep = prepare_preference_dataset(store)
        if prep["sft_docs"]:
            out_dir = artifacts_dir / "runs" / f"scheduled_pref_{len(store.list_model_versions()) + 1}"
            sft_res = run_preference_tuning(
                store=store,
                base_checkpoint=base_ckpt,
                tokenizer_path=base_tok,
                output_dir=out_dir,
                steps=4,
            )
            store.upsert_model_version(
                {
                    "model_name": f"{sft_res['model_name']}-pref",
                    "checkpoint_path": sft_res["latest_checkpoint"],
                    "tokenizer_path": sft_res["tokenizer_path"],
                    "train_type": sft_res["train_type"],
                    "step": sft_res["cumulative_step"],
                    "train_loss": sft_res["latest_loss"],
                    "status": "candidate",
                }
            )
            if run_eval_on_candidate:
                eval_res = run_evaluation(
                    store=store,
                    checkpoint_path=sft_res["latest_checkpoint"],
                    tokenizer_path=sft_res["tokenizer_path"],
                    user_id=user_id,
                    artifacts_dir=artifacts_dir,
                )

    store.log_audit(
        user_id,
        "scheduler:cycle",
        "continuous_learning",
        "ok",
        {"refreshed_sources": len(refresh_res["refreshed"]), "sft_ran": bool(sft_res)},
    )
    return {
        "knowledge_refresh": refresh_res,
        "preference_tuning": sft_res,
        "candidate_evaluation": eval_res,
    }



def run_due_scheduled_tasks(
    *,
    store: NovaStore,
    memory: MemoryManager,
    artifacts_dir: Path,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Execute enabled user schedules when due; destructive tools remain approval-gated."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    intervals = {
        "hourly": timedelta(hours=1),
        "daily": timedelta(days=1),
        "weekly": timedelta(days=7),
    }
    executed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    knowledge_refreshes: list[dict[str, Any]] = []
    acquisition = KnowledgeAcquisitionEngine(store, memory)

    for user in store.list_users():
        user_id = str(user["id"])
        try:
            refresh = acquisition.refresh_due_sources(user_id)
            if refresh["refreshed"] or refresh["errors"]:
                knowledge_refreshes.append({"user_id": user_id, **refresh})
        except Exception as exc:
            knowledge_refreshes.append({"user_id": user_id, "error": str(exc)})
        for task in store.list_scheduled_tasks(user_id):
            if not task.get("enabled"):
                continue
            if task["tool_name"] == "continuous_learning_cycle" and user.get("role") != "admin":
                skipped.append({"task_id": task["id"], "reason": "admin_role_required"})
                continue
            interval = intervals.get(str(task.get("interval_label", "")).strip().lower())
            if interval is None:
                skipped.append({"task_id": task["id"], "reason": "unsupported_interval"})
                continue
            last_run_raw = task.get("last_run_at")
            if last_run_raw:
                try:
                    last_run = datetime.fromisoformat(str(last_run_raw))
                    if last_run.tzinfo is None:
                        last_run = last_run.replace(tzinfo=timezone.utc)
                    if current - last_run.astimezone(timezone.utc) < interval:
                        continue
                except (TypeError, ValueError):
                    # An invalid timestamp is treated as due so the task can recover.
                    pass

            # Atomically claim the run; only one server replica can execute it.
            if not store.claim_scheduled_task_run(
                task["id"],
                interval.total_seconds(),
                current,
            ):
                continue
            try:
                if task["tool_name"] == "continuous_learning_cycle":
                    result = run_scheduled_maintenance_cycle(
                        user_id=user_id,
                        store=store,
                        memory=memory,
                        artifacts_dir=artifacts_dir,
                        run_feedback_sft=True,
                        run_eval_on_candidate=True,
                    )
                    status = "ok"
                else:
                    user_tools = ToolRegistry(
                        user_workspace_path(artifacts_dir / "workspace", user_id),
                        store,
                        memory,
                    )
                    result = user_tools.execute(
                        task["tool_name"],
                        user_id,
                        task.get("tool_args") or {},
                        approved_destructive=False,
                    )
                    status = str(result.get("status", "error"))
                store.log_audit(
                    user_id,
                    "scheduler:task",
                    str(task["id"]),
                    status,
                    {"tool_name": task["tool_name"], "interval": task["interval_label"]},
                )
                executed.append({
                    "task_id": task["id"],
                    "user_id": user_id,
                    "tool_name": task["tool_name"],
                    "status": status,
                    "result": result,
                })
            except Exception as exc:
                store.log_audit(
                    user_id,
                    "scheduler:task",
                    str(task["id"]),
                    "error",
                    {"tool_name": task["tool_name"], "error": str(exc)},
                )
                executed.append({
                    "task_id": task["id"],
                    "user_id": user_id,
                    "tool_name": task["tool_name"],
                    "status": "error",
                    "error": str(exc),
                })

    return {
        "knowledge_refreshes": knowledge_refreshes,
        "executed": executed,
        "skipped": skipped,
        "checked_at": current.isoformat(),
    }
