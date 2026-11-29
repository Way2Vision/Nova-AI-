"""Tests for NOVA AI runtime seeding, structured logging, and Phase 1 verification."""

import json
from pathlib import Path
import random
import tempfile
import unittest

from nova_core.runtime.diagnostics import collect_system_report, verify_phase1_environment
from nova_core.runtime.logging import StructuredLogger
from nova_core.runtime.seeding import seed_everything

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRuntime(unittest.TestCase):
    def test_seed_everything_reproducibility(self) -> None:
        seed_everything(1337)
        seq_a = [random.randint(0, 10_000) for _ in range(10)]
        seed_everything(1337)
        seq_b = [random.randint(0, 10_000) for _ in range(10)]
        self.assertEqual(seq_a, seq_b)

    def test_structured_logger_writes_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "events.jsonl"
            logger = StructuredLogger(log_path, run_name="test-run")
            logger.log_event("phase1_boot", step=0, metrics={"loss": 10.4})
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0])
            self.assertEqual(parsed["run_name"], "test-run")
            self.assertEqual(parsed["event"], "phase1_boot")
            self.assertEqual(parsed["metrics"]["loss"], 10.4)

    def test_system_report_and_phase1_verification(self) -> None:
        report = collect_system_report()
        self.assertGreaterEqual(report.cpu_cores, 1)
        self.assertIn(report.recommended_device, {"cpu", "cuda", "mps"})

        verification = verify_phase1_environment(REPO_ROOT)
        self.assertTrue(verification["passed"], msg=f"Verification failed: {verification}")


if __name__ == "__main__":
    unittest.main()
