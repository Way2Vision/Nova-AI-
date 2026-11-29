"""Integration tests for NOVA DB, Auth, Memory, Tools, Sandbox Isolation, Agent, and Service."""

from pathlib import Path
import tempfile
import unittest

from nova_core.agent.orchestrator import AgentOrchestrator
from nova_core.db.store import NovaStore
from nova_core.memory.manager import MemoryManager
from nova_core.tools.registry import ToolRegistry


class TestPlatformIntegration(unittest.TestCase):
    def test_auth_persistence_memory_and_knowledge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = NovaStore(Path(tmpdir) / "test.db")
            self.assertFalse(store.has_any_user())
            admin = store.create_user("admin@nova.local", "Lead Engineer", "secret123")
            self.assertEqual(admin["role"], "admin")
            self.assertIsNotNone(store.authenticate_user("admin@nova.local", "secret123"))
            self.assertIsNone(store.authenticate_user("admin@nova.local", "wrongpw"))

            memory = MemoryManager(store)
            # Secrets rejected from long-term memory
            with self.assertRaises(ValueError):
                memory.store_memory(admin["id"], "My key is sk-1234567890abcdef123456")

            mem = memory.store_memory(admin["id"], "Preferred programming language is Python 3.11")
            self.assertTrue(mem["approved"])

            idx_res = memory.index_document(
                admin["id"],
                "architecture.md",
                "NOVA AI uses RMSNorm, RoPE positional encoding, and Grouped-Query Attention.",
            )
            self.assertEqual(idx_res["chunks_indexed"], 1)

            hits = memory.retrieve_relevant(admin["id"], "What attention and language?")
            self.assertEqual(len(hits["memories"]), 1)
            self.assertEqual(len(hits["knowledge"]), 1)
            self.assertIn("Grouped-Query", hits["knowledge"][0]["content"])

    def test_tools_sandbox_and_security_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = NovaStore(root / "test.db")
            user = store.create_user("dev@nova.local", "Dev", "secret123")
            memory = MemoryManager(store)
            tools = ToolRegistry(root / "workspace", store, memory, sandbox_timeout_sec=5)

            # Path traversal blocked
            trav = tools.execute("file_ops", user["id"], {"action": "read", "path": "../../etc/passwd"})
            self.assertEqual(trav["status"], "error")

            # Python isolated execution succeeds
            py_res = tools.execute(
                "python_exec",
                user["id"],
                {"code": "print(sum([1, 2, 3, 4]))"},
            )
            self.assertEqual(py_res["status"], "ok")
            self.assertEqual(py_res["result"]["exit_code"], 0)
            self.assertEqual(py_res["result"]["stdout"].strip(), "10")

            # JavaScript isolated execution succeeds
            js_res = tools.execute(
                "javascript_exec",
                user["id"],
                {"code": "console.log([1, 2, 3].map(x => x * 2).join(','))"},
            )
            self.assertEqual(js_res["status"], "ok")
            self.assertEqual(js_res["result"]["stdout"].strip(), "2,4,6")

            # Math evaluator blocks arbitrary imports
            bad_math = tools.execute("math_eval", user["id"], {"expression": "__import__('os').system('ls')"})
            self.assertEqual(bad_math["status"], "error")

            # Multimodal procedural WAV & PPM generation
            wav = tools.execute("multimodal_media", user["id"], {"mode": "synthesize_audio", "freq_hz": 440, "duration_sec": 0.3})
            self.assertEqual(wav["status"], "ok")
            self.assertTrue((root / "workspace" / wav["result"]["path"]).exists())

    def test_agent_planning_execution_and_approval_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            store = NovaStore(root / "test.db")
            user = store.create_user("agent@nova.local", "Agent User", "secret123")
            memory = MemoryManager(store)
            tools = ToolRegistry(root / "workspace", store, memory)
            agent = AgentOrchestrator(store, tools, memory)

            # 1. Project generation + sandboxed test execution
            task = agent.run_task(user["id"], "Create project named calc_bot and test it")
            self.assertEqual(task["status"], "completed")
            self.assertTrue((root / "workspace/projects/calc_bot/main.py").exists())

            # 2. Destructive delete triggers approval gate
            tools.execute("file_ops", user["id"], {"action": "write", "path": "temp.txt", "content": "bye"})
            gated = agent.run_task(user["id"], "Delete file temp.txt")
            self.assertEqual(gated["status"], "waiting_approval")
            self.assertIsNotNone(gated["pending_approval"])

            resumed = agent.resume_after_approval(gated["id"], user["id"], approve=True)
            self.assertEqual(resumed["status"], "completed")
            self.assertFalse((root / "workspace/temp.txt").exists())


if __name__ == "__main__":
    unittest.main()
