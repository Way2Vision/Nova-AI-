"""Standalone FastAPI backend for NOVA AI (Docker / Private Cloud / Uvicorn deployment)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from nova_core.agent.orchestrator import AgentOrchestrator
from nova_core.config.schema import load_model_config, load_train_config
from nova_core.data.starter_corpus import STARTER_DATASETS
from nova_core.db.store import NovaStore
from nova_core.inference.provider import GenerationParams, load_provider_from_checkpoint
from nova_core.memory.manager import MemoryManager
from nova_core.tools.registry import ToolRegistry, user_workspace_path
from nova_core.train.engine import TrainingEngine


def create_fastapi_app(repo_root: str | Path | None = None) -> FastAPI:
    root = Path(repo_root or Path(__file__).resolve().parents[3]).resolve()
    artifacts = root / "artifacts"
    store = NovaStore(artifacts / "nova.db")
    memory = MemoryManager(store)
    tools = ToolRegistry(artifacts / "workspace", store, memory)
    agent = AgentOrchestrator(store, tools, memory)

    app = FastAPI(title="NOVA AI Platform API", version="0.2.0")
    env_secret = os.environ.get("NOVA_SESSION_SECRET", "")
    if any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV")) and len(env_secret) < 32:
        raise RuntimeError("NOVA_SESSION_SECRET must be set to at least 32 characters in production.")
    session_secret = env_secret if len(env_secret) >= 32 else secrets.token_hex(32)

    def sign_token(user: dict[str, Any]) -> str:
        payload = {"id": user["id"], "role": user["role"], "exp": int(time.time()) + 60 * 60 * 24 * 7}
        b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii").rstrip("=")
        sig = hmac.new(session_secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_token(token: str) -> dict[str, Any] | None:
        parts = token.split(".")
        if len(parts) != 2:
            return None
        b64, sig = parts
        expected = hmac.new(session_secret.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            padded = b64 + "=" * (-len(b64) % 4)
            data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
            if data.get("exp", 0) < time.time():
                return None
            return data
        except Exception:
            return None

    def require_user(authorization: str = Header(default="")) -> dict[str, Any]:
        if not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        token = authorization.removeprefix("Bearer ").strip()
        claims = verify_token(token)
        if not claims:
            raise HTTPException(status_code=401, detail="Invalid or expired session token")
        user = store.get_user_by_id(claims["id"])
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        return user

    class AuthPayload(BaseModel):
        email: str
        password: str
        display_name: str = ""

    class ChatPayload(BaseModel):
        conversation_id: str
        prompt: str
        temperature: float = 0.7
        max_new_tokens: int = 64

    class AgentPayload(BaseModel):
        goal: str

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "nova-fastapi", "has_env_secret": bool(env_secret)}

    @app.post("/api/auth/register")
    def register(body: AuthPayload) -> dict[str, Any]:
        try:
            user = store.create_user(body.email, body.display_name, body.password)
            return {"user": user, "token": sign_token(user)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/auth/login")
    def login(body: AuthPayload) -> dict[str, Any]:
        user = store.authenticate_user(body.email, body.password)
        if not user:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        return {"user": user, "token": sign_token(user)}

    @app.get("/api/tools")
    def list_tools(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        return {"tools": tools.list_tools(), "user_id": user["id"]}

    @app.post("/api/agent/tasks")
    def run_agent(body: AgentPayload, user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        user_tools = ToolRegistry(
            user_workspace_path(artifacts / "workspace", user["id"]),
            store,
            memory,
        )
        user_agent = AgentOrchestrator(store, user_tools, memory)
        return user_agent.run_task(user["id"], body.goal)

    @app.post("/api/v1/completions")
    def complete(body: ChatPayload, user: dict[str, Any] = Depends(require_user)) -> StreamingResponse:
        settings = store.get_system_settings()
        versions = store.list_model_versions()
        production_version = next(
            (item for item in versions if item.get("status") == "production"),
            None,
        )
        ckpt = str(settings.get("production_checkpoint") or "")
        if not ckpt or not production_version or not production_version.get("checkpoint_path"):
            raise HTTPException(status_code=503, detail="No published NOVA model is available.")
        if ckpt != production_version.get("checkpoint_path"):
            raise HTTPException(status_code=503, detail="Published model registry and production pointer disagree.")
        runs_root = (artifacts / "runs").resolve()
        checkpoint_path = Path(ckpt).expanduser().resolve()
        try:
            checkpoint_path.relative_to(runs_root)
        except ValueError as exc:
            raise HTTPException(status_code=503, detail="Published model path is invalid.") from exc
        if not checkpoint_path.is_file():
            raise HTTPException(status_code=503, detail="Published model checkpoint is missing.")
        release_dir = checkpoint_path.parent.parent.resolve()
        if not release_dir.name.startswith("published_"):
            raise HTTPException(status_code=503, detail="Production checkpoint is not an immutable published release.")
        try:
            release_manifest = json.loads((release_dir / "run_manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=503, detail="Published model release manifest is missing or invalid.") from exc
        if release_manifest.get("immutable_release") is not True:
            raise HTTPException(status_code=503, detail="Published model release is not marked immutable.")
        tok = str(production_version.get("tokenizer_path") or "")
        if not tok:
            tok = str(checkpoint_path.parent.parent / "tokenizer.json")
        tokenizer_path = Path(tok).expanduser().resolve()
        try:
            tokenizer_path.relative_to(checkpoint_path.parent.parent.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=503, detail="Published tokenizer path is invalid.") from exc
        is_peft_release = release_manifest.get("model_format") == "huggingface_peft"
        if is_peft_release:
            if checkpoint_path.name != "adapter_config.json" or not tokenizer_path.is_dir():
                raise HTTPException(status_code=503, detail="Published PEFT adapter or tokenizer directory is missing.")
        elif not tokenizer_path.is_file():
            raise HTTPException(status_code=503, detail="Published model tokenizer is missing.")
        provider = load_provider_from_checkpoint(str(checkpoint_path), str(tokenizer_path))

        def token_stream():
            for chunk in provider.stream_completion(
                body.prompt,
                params=GenerationParams(
                    max_new_tokens=body.max_new_tokens,
                    temperature=body.temperature,
                ),
            ):
                yield chunk

        return StreamingResponse(token_stream(), media_type="text/plain")

    @app.post("/api/train/run")
    def train_model(
        model_config: str = "configs/model/nova_pico_local.json",
        train_config: str = "configs/train/local_cpu_debug.json",
        dataset_id: str = "nova_core_foundations",
        user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, Any]:
        if user.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Only an administrator may train and publish NOVA models.")
        production = any(
            os.environ.get(name, "").lower() == "production"
            for name in ("NODE_ENV", "NOVA_ENV")
        )

        def config_file(raw: str, category: str) -> Path:
            allowed_dir = (root / "configs" / category).resolve()
            candidate = (root / raw).resolve()
            try:
                candidate.relative_to(allowed_dir)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Training config path is outside its approved directory.") from exc
            if not candidate.is_file():
                raise HTTPException(status_code=404, detail="Training config file was not found.")
            return candidate

        m_cfg = load_model_config(config_file(model_config, "model"))
        t_cfg = load_train_config(config_file(train_config, "train"))
        t_cfg.validate_against_model(m_cfg)

        if dataset_id not in STARTER_DATASETS:
            dataset_record = store.get_dataset_record(dataset_id)
            if not dataset_record or not dataset_record.get("training_eligible"):
                raise HTTPException(status_code=400, detail="Dataset is missing or not approved for training.")
            dataset_owner = dataset_record.get("created_by")
            if dataset_owner and dataset_owner != user["id"]:
                raise HTTPException(status_code=403, detail="Only the dataset owner may train on this custom dataset.")
            if not dataset_owner and user.get("role") != "admin":
                raise HTTPException(status_code=403, detail="Administrator permission is required for system-owned datasets.")

        from nova_core.hardware.probe import assess_training_feasibility

        feasibility = assess_training_feasibility(m_cfg, t_cfg)
        if not feasibility["feasible"]:
            raise HTTPException(
                status_code=400,
                detail="Training request exceeds detected hardware capacity: "
                + "; ".join(feasibility.get("warnings", [])),
            )
        max_steps = int(os.environ.get("NOVA_MAX_TRAINING_STEPS", "10000"))
        if t_cfg.max_steps > max_steps:
            raise HTTPException(
                status_code=400,
                detail=f"Training request exceeds NOVA_MAX_TRAINING_STEPS ({max_steps:,}).",
            )

        max_active_jobs = (
            int(os.environ.get("NOVA_MAX_ACTIVE_TRAINING_JOBS", "1"))
            if production else None
        )
        job = store.create_training_job(
            user["id"],
            t_cfg.run_name,
            m_cfg.model_name,
            dataset_id,
            "auto",
            {"model": m_cfg.to_dict(), "train": t_cfg.to_dict()},
            t_cfg.max_steps,
            max_active_jobs=max_active_jobs,
        )
        run_dir = artifacts / "runs" / job["id"]
        dataset_record = store.get_dataset_record(dataset_id)
        dataset_owner_id = dataset_record.get("created_by") if dataset_record else None
        engine = TrainingEngine(m_cfg, t_cfg, run_dir)
        store.update_training_job(job["id"], status="running")
        try:
            summary = engine.run(dataset_id=dataset_id)
        except Exception as exc:
            store.update_training_job(
                job["id"],
                status="failed",
                error_message=str(exc),
            )
            raise HTTPException(status_code=500, detail="Training failed; inspect the job error details.") from exc
        manifest = {
            "run_id": job["id"],
            "model_name": m_cfg.model_name,
            "dataset_id": dataset_id,
            "created_by": user["id"],
            "dataset_owner_id": dataset_owner_id,
            "training_eligible": bool(dataset_record.get("training_eligible", True)) if dataset_record else True,
            "steps_completed": summary.get("steps_completed", 0),
            "latest_loss": summary.get("latest_loss"),
            "latest_val_loss": summary.get("latest_val_loss"),
            "checkpoint_path": summary.get("latest_checkpoint", ""),
            "tokenizer_path": summary.get("tokenizer_path", ""),
            "train_type": summary.get("train_type", "pretrain"),
            "backend": "auto",
        }
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        store.update_training_job(
            job["id"],
            status=summary["status"],
            checkpoint_path=summary["latest_checkpoint"],
            tokenizer_path=summary["tokenizer_path"],
            current_step=summary["steps_completed"],
            latest_loss=summary["history"][-1]["train_loss"] if summary["history"] else None,
        )
        return summary

    return app
