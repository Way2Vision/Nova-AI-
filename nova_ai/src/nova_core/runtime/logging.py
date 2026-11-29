"""Structured JSONL logger for reproducible training runs and diagnostics."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


class StructuredLogger:
    """Appends typed JSONL event records to disk with deterministic UTC timestamps."""

    def __init__(self, log_file: str | Path, run_name: str = "nova-run") -> None:
        self.log_file = Path(log_file)
        self.run_name = run_name
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def log_event(
        self,
        event: str,
        step: int | None = None,
        metrics: dict[str, Any] | None = None,
        level: str = "INFO",
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": self.run_name,
            "level": level.upper(),
            "event": event,
        }
        if step is not None:
            record["step"] = step
        if metrics:
            record["metrics"] = metrics

        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()

        return record
