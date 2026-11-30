"""Parameterized SQLite storage engine mirroring the NOVA PostgreSQL schema."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any
import uuid


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str) -> str:
    """Hash password with per-user random salt using scrypt."""
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    salt = secrets.token_hex(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=16384,
        r=8,
        p=1,
        dklen=32,
    ).hex()
    return f"scrypt${salt}${derived}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored scrypt hash in constant time."""
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    _, salt, expected_hex = parts
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt.encode("utf-8"),
        n=16384,
        r=8,
        p=1,
        dklen=32,
    ).hex()
    return hmac.compare_digest(derived, expected_hex)


class NovaStore:
    """Thread-safe parameterized SQLite persistence store for NOVA AI."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'user')) DEFAULT 'user',
                    password_hash TEXT NOT NULL,
                    preferences_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    model_checkpoint TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
                    content TEXT NOT NULL,
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    scope TEXT NOT NULL CHECK (scope IN ('long_term', 'project', 'session')),
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    approved INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_chunks (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    document_name TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    tokens_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS training_jobs (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    run_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    checkpoint_path TEXT NOT NULL DEFAULT '',
                    tokenizer_path TEXT NOT NULL DEFAULT '',
                    current_step INTEGER NOT NULL DEFAULT 0,
                    max_steps INTEGER NOT NULL,
                    latest_loss REAL,
                    latest_val_loss REAL,
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS training_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
                    step INTEGER NOT NULL,
                    train_loss REAL NOT NULL,
                    val_loss REAL,
                    lr REAL NOT NULL,
                    grad_norm REAL NOT NULL,
                    tokens_per_sec REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_tasks (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    steps_json TEXT NOT NULL DEFAULT '[]',
                    pending_approval_json TEXT,
                    final_result TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scheduled_tasks (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    interval_label TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    tool_args_json TEXT NOT NULL DEFAULT '{}',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    last_run_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    action TEXT NOT NULL,
                    resource TEXT NOT NULL,
                    status TEXT NOT NULL,
                    detail_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS system_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dataset_catalog (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    download_url TEXT NOT NULL DEFAULT '',
                    license TEXT NOT NULL,
                    collection_date TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'en',
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    record_count INTEGER NOT NULL DEFAULT 0,
                    dedup_count INTEGER NOT NULL DEFAULT 0,
                    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
                    split_counts_json TEXT NOT NULL DEFAULT '{}',
                    processing_status TEXT NOT NULL DEFAULT 'ready',
                    training_eligible INTEGER NOT NULL DEFAULT 1,
                    version TEXT NOT NULL DEFAULT 'v1',
                    file_path TEXT NOT NULL DEFAULT '',
                    created_by TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback_entries (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    conversation_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    prompt_text TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    rating TEXT NOT NULL CHECK (rating IN ('helpful', 'not_helpful', 'correction')),
                    corrected_answer TEXT NOT NULL DEFAULT '',
                    consent_for_training INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending_review',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_sources (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    document_name TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    domain TEXT NOT NULL DEFAULT 'local',
                    title TEXT NOT NULL DEFAULT '',
                    reliability TEXT NOT NULL DEFAULT 'user_approved',
                    published_at TEXT NOT NULL DEFAULT '',
                    fetched_at TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    refresh_interval_hours INTEGER NOT NULL DEFAULT 24
                );

                CREATE TABLE IF NOT EXISTS evaluation_reports (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    model_name TEXT NOT NULL,
                    checkpoint_path TEXT NOT NULL,
                    eval_loss REAL,
                    perplexity REAL,
                    overall_score REAL NOT NULL,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    peak_rss_mb REAL NOT NULL DEFAULT 0.0,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    passed_gate INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    checkpoint_path TEXT UNIQUE NOT NULL,
                    tokenizer_path TEXT NOT NULL DEFAULT '',
                    train_type TEXT NOT NULL DEFAULT 'pretrain',
                    step INTEGER NOT NULL DEFAULT 0,
                    train_loss REAL,
                    eval_score REAL,
                    eval_report_id TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK (status IN ('candidate', 'production', 'archived', 'rolled_back')) DEFAULT 'candidate',
                    created_at TEXT NOT NULL,
                    promoted_at TEXT NOT NULL DEFAULT ''
                );
                """
            )

    # --- Users & Auth ---
    def has_any_user(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            return bool(row and row["cnt"] > 0)

    def create_user(
        self,
        email: str,
        display_name: str,
        password: str,
        role: str | None = None,
    ) -> dict[str, Any]:
        clean_email = email.strip().lower()
        if "@" not in clean_email or len(clean_email) < 5:
            raise ValueError("Valid email address is required.")
        pw_hash = hash_password(password)
        if role in {"admin", "user"}:
            assigned_role = role
        else:
            production = any(os.environ.get(name, "").lower() == "production" for name in ("NODE_ENV", "NOVA_ENV"))
            if production:
                bootstrap_email = os.environ.get("NOVA_BOOTSTRAP_ADMIN_EMAIL", "").strip().lower()
                with self._connect() as conn:
                    admin_exists = conn.execute(
                        "SELECT 1 FROM users WHERE role = 'admin' LIMIT 1"
                    ).fetchone() is not None
                assigned_role = (
                    "admin"
                    if bootstrap_email and clean_email == bootstrap_email and not admin_exists
                    else "user"
                )
            else:
                assigned_role = "user" if self.has_any_user() else "admin"
        uid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (id, email, display_name, role, password_hash, preferences_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, clean_email, display_name.strip() or clean_email.split("@")[0], assigned_role, pw_hash, "{}", now),
            )
        return self.get_user_by_id(uid)  # type: ignore[return-value]

    def authenticate_user(self, email: str, password: str) -> dict[str, Any] | None:
        clean_email = email.strip().lower()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            return None
        return self._sanitize_user(dict(row))

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return self._sanitize_user(dict(row)) if row else None

    def list_users(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY created_at ASC").fetchall()
        return [self._sanitize_user(dict(r)) for r in rows]

    def update_user_preferences(self, user_id: str, prefs: dict[str, Any]) -> dict[str, Any] | None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE users SET preferences_json = ? WHERE id = ?",
                (json.dumps(prefs), user_id),
            )
        return self.get_user_by_id(user_id)

    @staticmethod
    def _sanitize_user(row: dict[str, Any]) -> dict[str, Any]:
        row.pop("password_hash", None)
        row["preferences"] = json.loads(row.pop("preferences_json", "{}") or "{}")
        return row

    # --- Conversations & Messages ---
    def create_conversation(
        self,
        user_id: str,
        title: str = "New Conversation",
        system_prompt: str = "",
        model_checkpoint: str = "",
    ) -> dict[str, Any]:
        cid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, user_id, title, system_prompt, model_checkpoint, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, user_id, title.strip() or "New Conversation", system_prompt, model_checkpoint, now, now),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def list_conversations(self, user_id: str, search: str = "") -> list[dict[str, Any]]:
        with self._connect() as conn:
            if search.strip():
                like = f"%{search.strip()}%"
                rows = conn.execute(
                    """
                    SELECT DISTINCT c.* FROM conversations c
                    LEFT JOIN messages m ON m.conversation_id = c.id
                    WHERE c.user_id = ? AND (c.title LIKE ? OR m.content LIKE ?)
                    ORDER BY c.updated_at DESC
                    """,
                    (user_id, like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC",
                    (user_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: str, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            ).fetchone()
        return dict(row) if row else None

    def update_conversation(
        self,
        conversation_id: str,
        user_id: str,
        title: str | None = None,
        system_prompt: str | None = None,
        model_checkpoint: str | None = None,
    ) -> dict[str, Any] | None:
        conv = self.get_conversation(conversation_id, user_id)
        if not conv:
            return None
        next_title = title if title is not None else conv["title"]
        next_sys = system_prompt if system_prompt is not None else conv["system_prompt"]
        next_ckpt = model_checkpoint if model_checkpoint is not None else conv["model_checkpoint"]
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, system_prompt = ?, model_checkpoint = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (next_title, next_sys, next_ckpt, _utc_now(), conversation_id, user_id),
            )
        return self.get_conversation(conversation_id, user_id)

    def delete_conversation(self, conversation_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND user_id = ?",
                (conversation_id, user_id),
            )
            return cur.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        attachments: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        mid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, attachments_json, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    json.dumps(attachments or []),
                    json.dumps(metadata or {}),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (mid,)).fetchone()
        return self._decode_message(dict(row))  # type: ignore[arg-type]

    def list_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
        return [self._decode_message(dict(r)) for r in rows]

    def update_message_content(self, message_id: str, conversation_id: str, new_content: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE messages SET content = ? WHERE id = ? AND conversation_id = ?",
                (new_content, message_id, conversation_id),
            )
            return cur.rowcount > 0

    def delete_messages_after(self, conversation_id: str, message_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT created_at FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            ).fetchone()
            if not row:
                return 0
            cur = conn.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND created_at > ?",
                (conversation_id, row["created_at"]),
            )
            return cur.rowcount

    def delete_message(self, message_id: str, conversation_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM messages WHERE id = ? AND conversation_id = ?",
                (message_id, conversation_id),
            )
            return cur.rowcount > 0

    @staticmethod
    def _decode_message(row: dict[str, Any]) -> dict[str, Any]:
        row["attachments"] = json.loads(row.pop("attachments_json", "[]") or "[]")
        row["metadata"] = json.loads(row.pop("metadata_json", "{}") or "{}")
        return row

    # --- Training Jobs & Metrics ---
    def create_training_job(
        self,
        user_id: str,
        run_name: str,
        model_name: str,
        dataset_id: str,
        backend: str,
        config: dict[str, Any],
        max_steps: int,
        max_active_jobs: int | None = None,
        max_active_per_user: int = 1,
    ) -> dict[str, Any]:
        jid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            if max_active_jobs is not None:
                if max_active_jobs < 1 or max_active_per_user < 1:
                    raise ValueError("Training concurrency limits must be positive integers.")
                conn.execute("BEGIN IMMEDIATE")
                active_statuses = ("pending", "running", "paused")
                placeholders = ",".join("?" for _ in active_statuses)
                active_global = int(conn.execute(
                    f"SELECT COUNT(*) FROM training_jobs WHERE status IN ({placeholders})",
                    active_statuses,
                ).fetchone()[0])
                active_user = int(conn.execute(
                    f"SELECT COUNT(*) FROM training_jobs WHERE user_id = ? AND status IN ({placeholders})",
                    (user_id, *active_statuses),
                ).fetchone()[0])
                if active_user >= max_active_per_user:
                    raise ValueError("You already have the maximum number of active training jobs.")
                if active_global >= max_active_jobs:
                    raise ValueError("NOVA has reached its active training-job capacity. Try again later.")
            conn.execute(
                """
                INSERT INTO training_jobs (
                    id, user_id, run_name, model_name, dataset_id, status, backend,
                    config_json, max_steps, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)
                """,
                (jid, user_id, run_name, model_name, dataset_id, backend, json.dumps(config), max_steps, now, now),
            )
        return self.get_training_job(jid)  # type: ignore[return-value]

    def update_training_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        checkpoint_path: str | None = None,
        tokenizer_path: str | None = None,
        current_step: int | None = None,
        latest_loss: float | None = None,
        latest_val_loss: float | None = None,
        error_message: str | None = None,
    ) -> dict[str, Any] | None:
        job = self.get_training_job(job_id)
        if not job:
            return None
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE training_jobs
                SET status = ?, checkpoint_path = ?, tokenizer_path = ?, current_step = ?,
                    latest_loss = ?, latest_val_loss = ?, error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status if status is not None else job["status"],
                    checkpoint_path if checkpoint_path is not None else job["checkpoint_path"],
                    tokenizer_path if tokenizer_path is not None else job["tokenizer_path"],
                    current_step if current_step is not None else job["current_step"],
                    latest_loss if latest_loss is not None else job["latest_loss"],
                    latest_val_loss if latest_val_loss is not None else job["latest_val_loss"],
                    error_message if error_message is not None else job["error_message"],
                    _utc_now(),
                    job_id,
                ),
            )
        return self.get_training_job(job_id)

    def append_training_metric(self, job_id: str, metric: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO training_metrics (job_id, step, train_loss, val_loss, lr, grad_norm, tokens_per_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    int(metric["step"]),
                    float(metric["train_loss"]),
                    float(metric["val_loss"]) if metric.get("val_loss") is not None else None,
                    float(metric["lr"]),
                    float(metric["grad_norm"]),
                    float(metric["tokens_per_sec"]),
                    _utc_now(),
                ),
            )

    def get_training_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            metrics = conn.execute(
                "SELECT step, train_loss, val_loss, lr, grad_norm, tokens_per_sec, created_at FROM training_metrics WHERE job_id = ? ORDER BY step ASC",
                (job_id,),
            ).fetchall()
        out = dict(row)
        out["config"] = json.loads(out.pop("config_json", "{}") or "{}")
        out["metrics"] = [dict(m) for m in metrics]
        return out

    def list_training_jobs(self, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if user_id:
                rows = conn.execute(
                    "SELECT * FROM training_jobs WHERE user_id = ? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM training_jobs ORDER BY created_at DESC").fetchall()
        jobs: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["config"] = json.loads(item.pop("config_json", "{}") or "{}")
            jobs.append(item)
        return jobs

    # --- Memories & Knowledge Base ---
    def add_memory(
        self,
        user_id: str,
        content: str,
        scope: str = "long_term",
        tags: list[str] | None = None,
        approved: bool = True,
    ) -> dict[str, Any]:
        mid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO memories (id, user_id, scope, content, tags_json, approved, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, user_id, scope, content.strip(), json.dumps(tags or []), 1 if approved else 0, now),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
        item = dict(row)  # type: ignore[arg-type]
        item["tags"] = json.loads(item.pop("tags_json", "[]"))
        item["approved"] = bool(item["approved"])
        return item

    def list_memories(self, user_id: str, scope: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if scope:
                rows = conn.execute(
                    "SELECT * FROM memories WHERE user_id = ? AND scope = ? ORDER BY created_at DESC",
                    (user_id, scope),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["tags"] = json.loads(item.pop("tags_json", "[]"))
            item["approved"] = bool(item["approved"])
            out.append(item)
        return out

    def delete_memory(self, memory_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ? AND user_id = ?", (memory_id, user_id))
            return cur.rowcount > 0

    def add_knowledge_chunks(
        self,
        user_id: str,
        document_name: str,
        chunks: list[tuple[str, dict[str, float]]],
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM knowledge_chunks WHERE user_id = ? AND document_name = ?",
                (user_id, document_name),
            )
            for idx, (text, tf_vec) in enumerate(chunks):
                conn.execute(
                    """
                    INSERT INTO knowledge_chunks (id, user_id, document_name, chunk_index, content, tokens_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (str(uuid.uuid4()), user_id, document_name, idx, text, json.dumps(tf_vec), now),
                )
        return len(chunks)

    def list_knowledge_chunks(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_chunks WHERE user_id = ? ORDER BY document_name ASC, chunk_index ASC",
                (user_id,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["tokens"] = json.loads(item.pop("tokens_json", "{}") or "{}")
            out.append(item)
        return out

    def delete_knowledge_document(self, user_id: str, document_name: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM knowledge_chunks WHERE user_id = ? AND document_name = ?",
                (user_id, document_name),
            )
            return cur.rowcount

    # --- Agent Tasks & Scheduled Tasks ---
    def save_agent_task(
        self,
        task_id: str,
        user_id: str,
        goal: str,
        status: str,
        plan: list[dict[str, Any]],
        steps: list[dict[str, Any]],
        pending_approval: dict[str, Any] | None,
        final_result: str,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute("SELECT id FROM agent_tasks WHERE id = ?", (task_id,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE agent_tasks
                    SET status = ?, plan_json = ?, steps_json = ?, pending_approval_json = ?, final_result = ?, updated_at = ?
                    WHERE id = ? AND user_id = ?
                    """,
                    (
                        status,
                        json.dumps(plan),
                        json.dumps(steps),
                        json.dumps(pending_approval) if pending_approval else None,
                        final_result,
                        now,
                        task_id,
                        user_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO agent_tasks (id, user_id, goal, status, plan_json, steps_json, pending_approval_json, final_result, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        user_id,
                        goal,
                        status,
                        json.dumps(plan),
                        json.dumps(steps),
                        json.dumps(pending_approval) if pending_approval else None,
                        final_result,
                        now,
                        now,
                    ),
                )
        return self.get_agent_task(task_id, user_id)  # type: ignore[return-value]

    def get_agent_task(self, task_id: str, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM agent_tasks WHERE id = ? AND user_id = ?",
                (task_id, user_id),
            ).fetchone()
        return self._decode_agent_task(dict(row)) if row else None

    def list_agent_tasks(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM agent_tasks WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        return [self._decode_agent_task(dict(r)) for r in rows]

    @staticmethod
    def _decode_agent_task(row: dict[str, Any]) -> dict[str, Any]:
        row["plan"] = json.loads(row.pop("plan_json", "[]") or "[]")
        row["steps"] = json.loads(row.pop("steps_json", "[]") or "[]")
        pa = row.pop("pending_approval_json", None)
        row["pending_approval"] = json.loads(pa) if pa else None
        return row

    def create_scheduled_task(
        self,
        user_id: str,
        name: str,
        interval_label: str,
        tool_name: str,
        tool_args: dict[str, Any],
    ) -> dict[str, Any]:
        if interval_label not in {"hourly", "daily", "weekly"}:
            raise ValueError("Schedule interval must be hourly, daily, or weekly.")
        if not tool_name.strip():
            raise ValueError("Scheduled tool name is required.")
        sid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scheduled_tasks (id, user_id, name, interval_label, tool_name, tool_args_json, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (sid, user_id, name, interval_label, tool_name, json.dumps(tool_args), now),
            )
            row = conn.execute("SELECT * FROM scheduled_tasks WHERE id = ?", (sid,)).fetchone()
        item = dict(row)  # type: ignore[arg-type]
        item["tool_args"] = json.loads(item.pop("tool_args_json", "{}"))
        item["enabled"] = bool(item["enabled"])
        return item

    def list_scheduled_tasks(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["tool_args"] = json.loads(item.pop("tool_args_json", "{}"))
            item["enabled"] = bool(item["enabled"])
            out.append(item)
        return out

    # --- Audit Logs & System Settings ---
    def log_audit(
        self,
        user_id: str | None,
        action: str,
        resource: str,
        status: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (user_id, action, resource, status, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, action, resource, status, json.dumps(detail or {}), _utc_now()),
            )

    def list_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["detail"] = json.loads(item.pop("detail_json", "{}"))
            out.append(item)
        return out

    def get_system_settings(self) -> dict[str, Any]:
        defaults = {
            "deployment_mode": "local",
            "active_checkpoint": "",
            "active_tokenizer": "",
            "remote_inference_url": "",
            "sandbox_timeout_sec": 8,
            "allow_web_research": True,
        }
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM system_settings").fetchall()
        for r in rows:
            defaults[r["key"]] = json.loads(r["value_json"])
        return defaults

    def update_system_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO system_settings (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v), now),
                )
        return self.get_system_settings()

    # --- Dataset Catalog & Provenance ---
    def upsert_dataset_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dataset_catalog (
                    id, name, source, download_url, license, collection_date, language,
                    size_bytes, record_count, dedup_count, pii_redacted_count, split_counts_json,
                    processing_status, training_eligible, version, file_path, created_by, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    source = excluded.source,
                    download_url = excluded.download_url,
                    license = excluded.license,
                    collection_date = excluded.collection_date,
                    language = excluded.language,
                    size_bytes = excluded.size_bytes,
                    record_count = excluded.record_count,
                    dedup_count = excluded.dedup_count,
                    pii_redacted_count = excluded.pii_redacted_count,
                    split_counts_json = excluded.split_counts_json,
                    processing_status = excluded.processing_status,
                    training_eligible = excluded.training_eligible,
                    version = excluded.version,
                    file_path = excluded.file_path
                """,
                (
                    rec["id"],
                    rec["name"],
                    rec["source"],
                    rec.get("download_url", ""),
                    rec["license"],
                    rec.get("collection_date", now[:10]),
                    rec.get("language", "en"),
                    int(rec.get("size_bytes", 0)),
                    int(rec.get("record_count", 0)),
                    int(rec.get("dedup_count", 0)),
                    int(rec.get("pii_redacted_count", 0)),
                    json.dumps(rec.get("split_counts", {})),
                    rec.get("processing_status", "ready"),
                    1 if rec.get("training_eligible", True) else 0,
                    rec.get("version", "v1"),
                    rec.get("file_path", ""),
                    rec.get("created_by"),
                    rec.get("created_at", now),
                ),
            )
            row = conn.execute("SELECT * FROM dataset_catalog WHERE id = ?", (rec["id"],)).fetchone()
        return self._decode_dataset_row(dict(row))  # type: ignore[arg-type]

    def list_dataset_records(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM dataset_catalog ORDER BY created_at DESC, id ASC").fetchall()
        return [self._decode_dataset_row(dict(r)) for r in rows]

    def get_dataset_record(self, dataset_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM dataset_catalog WHERE id = ?", (dataset_id,)).fetchone()
        return self._decode_dataset_row(dict(row)) if row else None

    def delete_dataset_record(self, dataset_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM dataset_catalog WHERE id = ?", (dataset_id,))
            return cur.rowcount > 0

    @staticmethod
    def _decode_dataset_row(row: dict[str, Any]) -> dict[str, Any]:
        row["split_counts"] = json.loads(row.pop("split_counts_json", "{}") or "{}")
        row["training_eligible"] = bool(row["training_eligible"])
        return row

    # --- Feedback & Preference Pairs ---
    def add_feedback(
        self,
        user_id: str,
        conversation_id: str,
        message_id: str,
        prompt_text: str,
        response_text: str,
        rating: str,
        corrected_answer: str = "",
        consent_for_training: bool = False,
        status: str = "pending_review",
    ) -> dict[str, Any]:
        fid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_entries (
                    id, user_id, conversation_id, message_id, prompt_text, response_text,
                    rating, corrected_answer, consent_for_training, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fid,
                    user_id,
                    conversation_id,
                    message_id,
                    prompt_text,
                    response_text,
                    rating,
                    corrected_answer,
                    1 if consent_for_training else 0,
                    status,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM feedback_entries WHERE id = ?", (fid,)).fetchone()
        item = dict(row)  # type: ignore[arg-type]
        item["consent_for_training"] = bool(item["consent_for_training"])
        return item

    def list_feedback(self, user_id: str | None = None, consented_only: bool = False) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if consented_only:
            clauses.append("consent_for_training = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM feedback_entries {where} ORDER BY created_at DESC",
                tuple(params),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["consent_for_training"] = bool(item["consent_for_training"])
            out.append(item)
        return out

    def update_feedback_status(self, feedback_id: str, status: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            conn.execute("UPDATE feedback_entries SET status = ? WHERE id = ?", (status, feedback_id))
            row = conn.execute("SELECT * FROM feedback_entries WHERE id = ?", (feedback_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["consent_for_training"] = bool(item["consent_for_training"])
        return item

    # --- Knowledge Source Provenance ---
    def upsert_knowledge_source(self, src: dict[str, Any]) -> dict[str, Any]:
        sid = src.get("id") or str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM knowledge_sources WHERE user_id = ? AND document_name = ?",
                (src["user_id"], src["document_name"]),
            )
            conn.execute(
                """
                INSERT INTO knowledge_sources (
                    id, user_id, document_name, url, domain, title, reliability,
                    published_at, fetched_at, content_hash, chunk_count, refresh_interval_hours
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    src["user_id"],
                    src["document_name"],
                    src.get("url", ""),
                    src.get("domain", "local"),
                    src.get("title", src["document_name"]),
                    src.get("reliability", "user_approved"),
                    src.get("published_at", ""),
                    src.get("fetched_at", now),
                    src["content_hash"],
                    int(src.get("chunk_count", 0)),
                    int(src.get("refresh_interval_hours", 24)),
                ),
            )
            row = conn.execute("SELECT * FROM knowledge_sources WHERE id = ?", (sid,)).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def list_knowledge_sources(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM knowledge_sources WHERE user_id = ? ORDER BY fetched_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_knowledge_source(self, user_id: str, document_name: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM knowledge_sources WHERE user_id = ? AND document_name = ?",
                (user_id, document_name),
            )

    # --- Evaluation Reports & Model Registry ---
    def save_evaluation_report(self, rep: dict[str, Any]) -> dict[str, Any]:
        eid = rep.get("id") or str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_reports (
                    id, user_id, model_name, checkpoint_path, eval_loss, perplexity,
                    overall_score, latency_ms, peak_rss_mb, metrics_json, passed_gate, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    rep.get("user_id"),
                    rep["model_name"],
                    rep["checkpoint_path"],
                    rep.get("eval_loss"),
                    rep.get("perplexity"),
                    float(rep["overall_score"]),
                    float(rep.get("latency_ms", 0.0)),
                    float(rep.get("peak_rss_mb", 0.0)),
                    json.dumps(rep.get("metrics", {})),
                    1 if rep.get("passed_gate", False) else 0,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM evaluation_reports WHERE id = ?", (eid,)).fetchone()
        return self._decode_eval_row(dict(row))  # type: ignore[arg-type]

    def list_evaluation_reports(
        self,
        limit: int = 50,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        safe_limit = min(max(int(limit), 1), 200)
        with self._connect() as conn:
            if user_id is None:
                rows = conn.execute(
                    "SELECT * FROM evaluation_reports ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM evaluation_reports WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                    (user_id, safe_limit),
                ).fetchall()
        return [self._decode_eval_row(dict(r)) for r in rows]

    def get_evaluation_report(self, report_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM evaluation_reports WHERE id = ?", (report_id,)).fetchone()
        return self._decode_eval_row(dict(row)) if row else None

    @staticmethod
    def _decode_eval_row(row: dict[str, Any]) -> dict[str, Any]:
        row["metrics"] = json.loads(row.pop("metrics_json", "{}") or "{}")
        row["passed_gate"] = bool(row["passed_gate"])
        return row

    def upsert_model_version(self, ver: dict[str, Any]) -> dict[str, Any]:
        vid = ver.get("id") or str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM model_versions WHERE checkpoint_path = ?",
                (ver["checkpoint_path"],),
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE model_versions
                    SET model_name = ?, tokenizer_path = ?, train_type = ?, step = ?,
                        train_loss = COALESCE(?, train_loss),
                        eval_score = COALESCE(?, eval_score),
                        eval_report_id = CASE WHEN ? != '' THEN ? ELSE eval_report_id END,
                        status = COALESCE(?, status)
                    WHERE checkpoint_path = ?
                    """,
                    (
                        ver["model_name"],
                        ver.get("tokenizer_path", ""),
                        ver.get("train_type", existing["train_type"]),
                        int(ver.get("step", existing["step"])),
                        ver.get("train_loss"),
                        ver.get("eval_score"),
                        ver.get("eval_report_id", ""),
                        ver.get("eval_report_id", ""),
                        ver.get("status"),
                        ver["checkpoint_path"],
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO model_versions (
                        id, model_name, checkpoint_path, tokenizer_path, train_type, step,
                        train_loss, eval_score, eval_report_id, status, created_at, promoted_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        vid,
                        ver["model_name"],
                        ver["checkpoint_path"],
                        ver.get("tokenizer_path", ""),
                        ver.get("train_type", "pretrain"),
                        int(ver.get("step", 0)),
                        ver.get("train_loss"),
                        ver.get("eval_score"),
                        ver.get("eval_report_id", ""),
                        ver.get("status") or "candidate",
                        now,
                        ver.get("promoted_at", ""),
                    ),
                )
            row = conn.execute(
                "SELECT * FROM model_versions WHERE checkpoint_path = ?",
                (ver["checkpoint_path"],),
            ).fetchone()
        return dict(row)  # type: ignore[arg-type]

    def list_model_versions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM model_versions ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def promote_model_version(self, checkpoint_path: str) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            target = conn.execute(
                "SELECT * FROM model_versions WHERE checkpoint_path = ?",
                (checkpoint_path,),
            ).fetchone()
            if not target:
                raise ValueError("Model version not registered.")
            # Archive current production model so rollback always stays possible
            conn.execute(
                "UPDATE model_versions SET status = 'archived' WHERE status = 'production' AND checkpoint_path != ?",
                (checkpoint_path,),
            )
            conn.execute(
                "UPDATE model_versions SET status = 'production', promoted_at = ? WHERE checkpoint_path = ?",
                (now, checkpoint_path),
            )
            row = conn.execute(
                "SELECT * FROM model_versions WHERE checkpoint_path = ?",
                (checkpoint_path,),
            ).fetchone()
        item = dict(row)  # type: ignore[arg-type]
        self.update_system_settings(
            {
                "active_checkpoint": item["checkpoint_path"],
                "active_tokenizer": item["tokenizer_path"],
                "production_checkpoint": item["checkpoint_path"],
            }
        )
        return item

    def rollback_production_model(self) -> dict[str, Any]:
        with self._connect() as conn:
            prev = conn.execute(
                """
                SELECT * FROM model_versions
                WHERE status IN ('archived', 'candidate') AND promoted_at != ''
                ORDER BY promoted_at DESC LIMIT 1
                """
            ).fetchone()
            if not prev:
                prev = conn.execute(
                    """
                    SELECT * FROM model_versions
                    WHERE status != 'production'
                    ORDER BY created_at DESC LIMIT 1
                    """
                ).fetchone()
            if not prev:
                raise ValueError("No previous model version available for rollback.")
            prev_path = prev["checkpoint_path"]
            conn.execute(
                "UPDATE model_versions SET status = 'rolled_back' WHERE status = 'production'"
            )
            conn.execute(
                "UPDATE model_versions SET status = 'production', promoted_at = ? WHERE checkpoint_path = ?",
                (_utc_now(), prev_path),
            )
            row = conn.execute(
                "SELECT * FROM model_versions WHERE checkpoint_path = ?",
                (prev_path,),
            ).fetchone()
        item = dict(row)  # type: ignore[arg-type]
        self.update_system_settings(
            {
                "active_checkpoint": item["checkpoint_path"],
                "active_tokenizer": item["tokenizer_path"],
                "production_checkpoint": item["checkpoint_path"],
            }
        )
        return item

    def claim_scheduled_task_run(
        self,
        task_id: str,
        interval_seconds: float,
        now: datetime | None = None,
    ) -> bool:
        """Atomically claim a due task so multiple app replicas cannot execute it twice."""
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        current = current.astimezone(timezone.utc)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT enabled, last_run_at FROM scheduled_tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
            if not row or not bool(row["enabled"]):
                conn.rollback()
                return False
            last_run_raw = row["last_run_at"]
            if last_run_raw:
                try:
                    last_run = datetime.fromisoformat(str(last_run_raw))
                    if last_run.tzinfo is None:
                        last_run = last_run.replace(tzinfo=timezone.utc)
                    if current - last_run.astimezone(timezone.utc) < timedelta(seconds=max(0.0, interval_seconds)):
                        conn.rollback()
                        return False
                except (TypeError, ValueError):
                    # Invalid timestamps are treated as due to allow recovery.
                    pass
            conn.execute(
                "UPDATE scheduled_tasks SET last_run_at = ? WHERE id = ?",
                (current.isoformat(), task_id),
            )
            conn.commit()
            return True

    def mark_scheduled_task_run(self, task_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE scheduled_tasks SET last_run_at = ? WHERE id = ?",
                (_utc_now(), task_id),
            )
