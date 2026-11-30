import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Bot, CheckCircle2, Play, ShieldAlert, Wrench, XCircle } from 'lucide-react';
import type { AgentTask, ToolSpec } from '../types/nova';

interface AgentToolsPanelProps {
  token: string;
}

export function AgentToolsPanel({ token }: AgentToolsPanelProps) {
  const [tools, setTools] = useState<ToolSpec[]>([]);
  const [tasks, setTasks] = useState<AgentTask[]>([]);
  const [goal, setGoal] = useState(
    'Create project named matrix_utils, run unit tests in sandbox, and generate report',
  );
  const [runningAgent, setRunningAgent] = useState(false);

  const [selectedTool, setSelectedTool] = useState('math_eval');
  const [toolArgsJson, setToolArgsJson] = useState('{\n  "expression": "(12 * 8) + sqrt(144)"\n}');
  const [toolOutput, setToolOutput] = useState('');
  const [runningTool, setRunningTool] = useState(false);

  const loadData = useCallback(async () => {
    const [tRes, aRes] = await Promise.all([
      fetch('/api/tools', { headers: { Authorization: `Bearer ${token}` } }),
      fetch('/api/agent/tasks', { headers: { Authorization: `Bearer ${token}` } }),
    ]);
    if (tRes.ok) setTools((await tRes.json()).tools || []);
    if (aRes.ok) setTasks((await aRes.json()).tasks || []);
  }, [token]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  async function handleRunAgent(e: FormEvent) {
    e.preventDefault();
    if (!goal.trim()) return;
    setRunningAgent(true);
    try {
      const res = await fetch('/api/agent/tasks', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ goal }),
      });
      if (res.ok) await loadData();
    } finally {
      setRunningAgent(false);
    }
  }

  async function handleApproval(taskId: string, approve: boolean) {
    await fetch(`/api/agent/tasks/${taskId}/approve`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ approve }),
    });
    await loadData();
  }

  async function handleExecuteTool() {
    setRunningTool(true);
    try {
      const parsed = JSON.parse(toolArgsJson);
      const res = await fetch('/api/tools/execute', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ tool_name: selectedTool, args: parsed }),
      });
      setToolOutput(JSON.stringify(await res.json(), null, 2));
    } catch (err) {
      setToolOutput(err instanceof Error ? err.message : 'Invalid JSON arguments');
    } finally {
      setRunningTool(false);
    }
  }

  return (
    <div className="space-y-8">
      {/* Autonomous Agent Runner */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 space-y-4">
        <div className="flex items-center gap-2">
          <Bot className="w-5 h-5 text-blue-600" />
          <div>
            <h1 className="text-lg font-bold">Rule-Based Multi-Step Task Runner</h1>
            <p className="text-xs text-slate-500">
              Uses a deterministic planner to select internal tools, checks execution results, and pauses for separate approval before destructive operations.
            </p>
          </div>
        </div>

        <form onSubmit={handleRunAgent} className="flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            placeholder="Enter multi-step task (e.g., Calculate (25*4)+sqrt(81), or Delete file old.txt)..."
            className="flex-1 px-3 py-2 text-sm rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
          />
          <button
            type="submit"
            disabled={runningAgent}
            className="inline-flex items-center justify-center gap-2 px-4 py-2 text-sm font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md cursor-pointer shrink-0"
          >
            <Play className="w-4 h-4" />
            {runningAgent ? 'Executing Plan...' : 'Run Agent Task'}
          </button>
        </form>

        <div className="space-y-3 pt-2">
          {tasks.length === 0 ? (
            <div className="text-xs text-slate-500">No agent tasks executed yet.</div>
          ) : (
            tasks.map((task) => (
              <div
                key={task.id}
                className="border border-slate-200 dark:border-slate-800 rounded-md p-4 space-y-3 bg-slate-50 dark:bg-slate-950"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="text-sm font-semibold">{task.goal}</div>
                  <span
                    className={`inline-flex items-center gap-1 text-xs font-mono font-semibold uppercase ${
                      task.status === 'completed'
                        ? 'text-emerald-600'
                        : task.status === 'waiting_approval'
                        ? 'text-amber-600'
                        : task.status === 'failed' || task.status === 'cancelled'
                        ? 'text-rose-600'
                        : 'text-blue-600'
                    }`}
                  >
                    {task.status === 'completed' && <CheckCircle2 className="w-3.5 h-3.5" />}
                    {task.status === 'waiting_approval' && <ShieldAlert className="w-3.5 h-3.5" />}
                    {task.status === 'failed' && <XCircle className="w-3.5 h-3.5" />}
                    {task.status}
                  </span>
                </div>

                {task.pending_approval && (
                  <div className="p-3 rounded bg-amber-50 dark:bg-amber-950/60 border border-amber-300 dark:border-amber-800 flex flex-wrap items-center justify-between gap-3 text-xs">
                    <div>
                      <div className="font-semibold text-amber-900 dark:text-amber-200">
                        Approval Required: {task.pending_approval.title}
                      </div>
                      <div className="text-amber-800 dark:text-amber-300 mt-0.5">
                        {task.pending_approval.reason}
                      </div>
                    </div>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => handleApproval(task.id, true)}
                        className="px-3 py-1.5 rounded bg-emerald-600 text-white font-semibold cursor-pointer"
                      >
                        Approve &amp; Execute
                      </button>
                      <button
                        type="button"
                        onClick={() => handleApproval(task.id, false)}
                        className="px-3 py-1.5 rounded bg-rose-600 text-white font-semibold cursor-pointer"
                      >
                        Reject
                      </button>
                    </div>
                  </div>
                )}

                <div className="space-y-1.5 text-xs">
                  {task.steps.map((s) => (
                    <div
                      key={s.step_id}
                      className="p-2 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 flex flex-col gap-1"
                    >
                      <div className="flex items-center justify-between font-mono">
                        <span>
                          Step {s.step_id} · {s.tool} — {s.title}
                        </span>
                        <span className={s.status === 'completed' ? 'text-emerald-600' : 'text-rose-600'}>
                          {s.status}
                        </span>
                      </div>
                      <pre className="text-[11px] font-mono text-slate-600 dark:text-slate-400 overflow-x-auto">
                        {JSON.stringify(s.output)}
                      </pre>
                    </div>
                  ))}
                </div>
              </div>
            ))
          )}
        </div>
      </section>

      {/* 14 Internal Tools Direct Console */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-3">
          <div className="flex items-center gap-2">
            <Wrench className="w-4 h-4 text-blue-600" />
            <h2 className="text-base font-semibold">Built-in Internal Tool Registry ({tools.length})</h2>
          </div>
          <div className="divide-y divide-slate-100 dark:divide-slate-800 max-h-96 overflow-y-auto text-xs">
            {tools.map((t) => (
              <button
                key={t.name}
                type="button"
                onClick={() => {
                  setSelectedTool(t.name);
                  if (t.name === 'math_eval') setToolArgsJson('{\n  "expression": "(12 * 8) + sqrt(144)"\n}');
                  else if (t.name === 'spreadsheet_gen')
                    setToolArgsJson('{\n  "filename": "metrics.csv",\n  "rows": [{"model": "nova-pico", "loss": 2.1}]\n}');
                  else if (t.name === 'data_analyze')
                    setToolArgsJson('{\n  "csv_text": "x,y\\n1,10\\n2,20\\n3,30"\n}');
                  else if (t.name === 'db_query')
                    setToolArgsJson('{\n  "sql": "SELECT model_name, status, current_step FROM training_jobs"\n}');
                  else setToolArgsJson('{}');
                }}
                className={`w-full text-left py-2.5 px-2 rounded transition-colors cursor-pointer ${
                  selectedTool === t.name ? 'bg-blue-50 dark:bg-blue-950/60' : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                }`}
              >
                <div className="flex items-center justify-between font-mono font-semibold">
                  <span>{t.name}</span>
                  <span className="text-slate-500">{t.category} · {t.permission_tier}</span>
                </div>
                <p className="text-slate-600 dark:text-slate-400 mt-0.5">{t.description}</p>
              </button>
            ))}
          </div>
        </div>

        <div className="lg:col-span-6 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold font-mono">Test Tool: {selectedTool}</h3>
            <button
              type="button"
              onClick={handleExecuteTool}
              disabled={runningTool}
              className="px-3 py-1.5 text-xs font-semibold text-white bg-slate-900 dark:bg-blue-600 rounded cursor-pointer"
            >
              {runningTool ? 'Running...' : 'Execute Tool'}
            </button>
          </div>
          <textarea
            rows={6}
            value={toolArgsJson}
            onChange={(e) => setToolArgsJson(e.target.value)}
            className="w-full p-3 rounded bg-slate-950 text-slate-100 font-mono text-xs"
          />
          <pre className="p-3 rounded bg-slate-950 text-emerald-300 font-mono text-xs min-h-[140px] max-h-64 overflow-auto">
            {toolOutput || 'Tool JSON response will appear here.'}
          </pre>
        </div>
      </section>
    </div>
  );
}
