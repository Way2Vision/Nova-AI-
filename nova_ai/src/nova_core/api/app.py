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
        ckpt = settings.get("active_checkpoint")
        tok = settings.get("active_tokenizer")
        if not ckpt or not Path(ckpt).exists():
            raise HTTPException(
                status_code=400,
                detail="No trained NOVA checkpoint loaded. Train a model first in the Training Dashboard.",
            )
        provider = load_provider_from_checkpoint(ckpt, tok or None)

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
        m_cfg = load_model_config(root / model_config)
        t_cfg = load_train_config(root / train_config)
        job = store.create_training_job(
            user["id"],
            t_cfg.run_name,
            m_cfg.model_name,
            dataset_id,
            "auto",
            {"model": m_cfg.to_dict(), "train": t_cfg.to_dict()},
            t_cfg.max_steps,
        )
        engine = TrainingEngine(m_cfg, t_cfg, artifacts / "runs" / job["id"])
        summary = engine.run(dataset_id=dataset_id)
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
