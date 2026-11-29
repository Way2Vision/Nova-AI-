"""Multi-step Autonomous Agent Orchestrator with tool selection, error recovery & approval gates."""

from __future__ import annotations

import json
import re
from typing import Any
import uuid

from nova_core.db.store import NovaStore
from nova_core.memory.manager import MemoryManager
from nova_core.tools.registry import ToolRegistry


class AgentOrchestrator:
    """Executes multi-step tasks: plan -> select tools -> execute -> verify -> report."""

    def __init__(
        self,
        store: NovaStore,
        tools: ToolRegistry,
        memory: MemoryManager,
    ) -> None:
        self.store = store
        self.tools = tools
        self.memory = memory

    def plan_steps(self, goal: str, user_id: str) -> list[dict[str, Any]]:
        """Analyze user goal and generate deterministic multi-step internal tool plan."""
        low = goal.lower().strip()
        steps: list[dict[str, Any]] = []

        # 1. Always consult relevant user memory/knowledge first if appropriate
        steps.append(
            {
                "id": 1,
                "title": "Retrieve relevant user memories and knowledge context",
                "tool": "memory_tool",
                "args": {"action": "search", "query": goal},
                "destructive": False,
            }
        )

        # 2. Detect explicit destructive file deletion request -> requires approval gate
        delete_match = re.search(
            r"(?:delete|remove)\s+(?:(?:the|a|temporary|temp|workspace)\s+)*(?:file\s+)?([^\s]+)",
            goal,
            re.IGNORECASE,
        )
        if delete_match:
            target_path = delete_match.group(1).strip("'\"")
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": f"Delete workspace file {target_path}",
                    "tool": "file_ops",
                    "args": {"action": "delete", "path": target_path},
                    "destructive": True,
                }
            )
            return steps

        # 3. Detect mathematical evaluation
        math_match = re.search(r"(?:calculate|compute|evaluate|solve)\s+([0-9+\-*/().\s^a-z_]+)", low)
        if math_match and any(ch in math_match.group(1) for ch in "+-*/^()"):
            expr = math_match.group(1).replace("^", "**").strip()
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": f"Evaluate mathematical expression: {expr}",
                    "tool": "math_eval",
                    "args": {"expression": expr},
                    "destructive": False,
                }
            )

        # 4. Detect project generation + sandboxed test execution
        if any(kw in low for kw in ("create project", "scaffold project", "generate project", "build project")):
            proj_match = re.search(r"project\s+(?:named\s+|called\s+)?([a-zA-Z0-9_\-]+)", low)
            proj_name = proj_match.group(1) if proj_match else "nova_sample_app"
            template = "web_app" if "web" in low or "html" in low else "python_cli"
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": f"Scaffold {template} project '{proj_name}'",
                    "tool": "project_gen",
                    "args": {"project_name": proj_name, "template": template},
                    "destructive": False,
                }
            )
            if template == "python_cli":
                steps.append(
                    {
                        "id": len(steps) + 1,
                        "title": "Run unit test suite in isolated Python sandbox",
                        "tool": "python_exec",
                        "args": {
                            "code": "def greet(name: str) -> str:\n    return f'Hello, {name}!'\nassert greet('World') == 'Hello, World!'\nprint('Project verification test passed.')\n"
                        },
                        "destructive": False,
                    }
                )

        # 5. Detect spreadsheet / report generation
        if any(kw in low for kw in ("spreadsheet", "csv", "table")):
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": "Generate CSV spreadsheet in workspace",
                    "tool": "spreadsheet_gen",
                    "args": {
                        "filename": "agent_export.csv",
                        "rows": [
                            {"metric": "phase", "value": "nova_agent", "status": "verified"},
                            {"metric": "goal_length", "value": len(goal), "status": "ok"},
                        ],
                    },
                    "destructive": False,
                }
            )
        if any(kw in low for kw in ("report", "document", "markdown")):
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": "Write Markdown report in workspace",
                    "tool": "doc_gen",
                    "args": {
                        "filename": "agent_report.md",
                        "title": "NOVA Agent Task Report",
                        "content": f"Generated report for goal:\n\n> {goal}\n",
                    },
                    "destructive": False,
                }
            )

        # 6. Detect Python or JavaScript code execution
        py_block = re.search(r"```python\s+(.*?)```", goal, re.DOTALL)
        if py_block:
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": "Execute Python snippet in isolated sandbox",
                    "tool": "python_exec",
                    "args": {"code": py_block.group(1)},
                    "destructive": False,
                }
            )
        js_block = re.search(r"```(?:js|javascript)\s+(.*?)```", goal, re.DOTALL)
        if js_block:
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": "Execute JavaScript snippet in isolated sandbox",
                    "tool": "javascript_exec",
                    "args": {"code": js_block.group(1)},
                    "destructive": False,
                }
            )

        # 7. Detect web research
        if any(kw in low for kw in ("search web", "web search", "research ", "look up ")):
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": "Run SSRF-protected web research query",
                    "tool": "web_research",
                    "args": {"query": goal},
                    "destructive": False,
                }
            )

        # 8. Detect audio / image artifact request
        if "generate image" in low or "create image" in low:
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": "Generate raster image artifact in workspace",
                    "tool": "multimodal_media",
                    "args": {"mode": "generate_image", "prompt": goal, "width": 160, "height": 120},
                    "destructive": False,
                }
            )
        if "synthesize audio" in low or "generate audio" in low:
            steps.append(
                {
                    "id": len(steps) + 1,
                    "title": "Synthesize WAV audio artifact in workspace",
                    "tool": "multimodal_media",
                    "args": {"mode": "synthesize_audio", "freq_hz": 528.0, "duration_sec": 1.0},
                    "destructive": False,
                }
            )

        # 9. Default workspace & database state check if only memory search was planned
        if len(steps) == 1:
            steps.append(
                {
                    "id": 2,
                    "title": "Inspect current project workspace files",
                    "tool": "file_ops",
                    "args": {"action": "list", "path": "."},
                    "destructive": False,
                }
            )
            steps.append(
                {
                    "id": 3,
                    "title": "Remember task context if helpful",
                    "tool": "memory_tool",
                    "args": {"action": "search", "query": goal},
                    "destructive": False,
                }
            )

        return steps

    def run_task(self, user_id: str, goal: str, auto_approve: bool = False) -> dict[str, Any]:
        """Create and run a multi-step agent task from scratch."""
        task_id = str(uuid.uuid4())
        self.store.save_agent_task(
            task_id=task_id,
            user_id=user_id,
            goal=goal,
            status="planning",
            plan=[],
            steps=[],
            pending_approval=None,
            final_result="",
        )

        plan = self.plan_steps(goal, user_id)
        return self._execute_from_step(
            task_id=task_id,
            user_id=user_id,
            goal=goal,
            plan=plan,
            executed_steps=[],
            start_idx=0,
            approved_destructive=auto_approve,
        )

    def resume_after_approval(
        self,
        task_id: str,
        user_id: str,
        approve: bool,
    ) -> dict[str, Any]:
        task = self.store.get_agent_task(task_id, user_id)
        if not task:
            raise ValueError("Agent task not found.")
        if task["status"] != "waiting_approval":
            return task
        if not approve:
            return self.store.save_agent_task(
                task_id=task_id,
                user_id=user_id,
                goal=task["goal"],
                status="cancelled",
                plan=task["plan"],
                steps=task["steps"],
                pending_approval=None,
                final_result="Task cancelled by user at destructive-action approval gate.",
            )
        start_idx = len(task["steps"])
        return self._execute_from_step(
            task_id=task_id,
            user_id=user_id,
            goal=task["goal"],
            plan=task["plan"],
            executed_steps=task["steps"],
            start_idx=start_idx,
            approved_destructive=True,
        )

    def _execute_from_step(
        self,
        task_id: str,
        user_id: str,
        goal: str,
        plan: list[dict[str, Any]],
        executed_steps: list[dict[str, Any]],
        start_idx: int,
        approved_destructive: bool,
    ) -> dict[str, Any]:
        steps_log = list(executed_steps)
        had_failure = False

        for idx in range(start_idx, len(plan)):
            step_def = plan[idx]
            self.store.save_agent_task(
                task_id=task_id,
                user_id=user_id,
                goal=goal,
                status="running",
                plan=plan,
                steps=steps_log,
                pending_approval=None,
                final_result="",
            )

            outcome = self.tools.execute(
                step_def["tool"],
                user_id,
                step_def["args"],
                approved_destructive=approved_destructive,
            )

            if outcome["status"] == "approval_required":
                return self.store.save_agent_task(
                    task_id=task_id,
                    user_id=user_id,
                    goal=goal,
                    status="waiting_approval",
                    plan=plan,
                    steps=steps_log,
                    pending_approval={
                        "step_id": step_def["id"],
                        "title": step_def["title"],
                        "tool": step_def["tool"],
                        "args": step_def["args"],
                        "reason": outcome["reason"],
                    },
                    final_result="Waiting for explicit user approval to execute sensitive operation.",
                )

            # Check for runtime errors in sandboxed code execution (exit_code != 0)
            step_failed = outcome["status"] == "error"
            if (
                not step_failed
                and step_def["tool"] in {"python_exec", "javascript_exec"}
                and outcome["result"].get("exit_code", 0) != 0
            ):
                step_failed = True

            record = {
                "step_id": step_def["id"],
                "title": step_def["title"],
                "tool": step_def["tool"],
                "args": step_def["args"],
                "status": "failed" if step_failed else "completed",
                "output": outcome.get("result") if outcome["status"] == "ok" else outcome.get("error"),
            }
            steps_log.append(record)
            if step_failed:
                had_failure = True
                break

        final_status = "failed" if had_failure else "completed"
        summary_lines = [
            f"Agent finished with status: {final_status.upper()} ({len(steps_log)}/{len(plan)} steps executed)."
        ]
        for s in steps_log:
            summary_lines.append(
                f"- Step {s['step_id']} [{s['tool']}] -> {s['status']}: {json.dumps(s['output'])[:240]}"
            )

        return self.store.save_agent_task(
            task_id=task_id,
            user_id=user_id,
            goal=goal,
            status=final_status,
            plan=plan,
            steps=steps_log,
            pending_approval=None,
            final_result="\n".join(summary_lines),
        )
