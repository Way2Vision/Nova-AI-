import { useCallback, useEffect, useState, type ChangeEvent } from 'react';
import { Download, FilePlus, FolderPlus, Play, Save, Trash2, Upload } from 'lucide-react';

interface WorkspaceItem {
  path: string;
  type: 'file' | 'dir';
  size_bytes: number;
}

interface CodingStudioProps {
  token: string;
  initialSnippet?: { lang: string; code: string } | null;
}

export function CodingStudio({ token, initialSnippet }: CodingStudioProps) {
  const [items, setItems] = useState<WorkspaceItem[]>([]);
  const [selectedPath, setSelectedPath] = useState('sandbox_demo.py');
  const [code, setCode] = useState(
    'def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nprimes = [x for x in range(2, 30) if is_prime(x)]\nprint("Primes < 30:", primes)\n',
  );
  const [language, setLanguage] = useState<'python' | 'javascript'>('python');
  const [terminalOut, setTerminalOut] = useState('');
  const [running, setRunning] = useState(false);
  const [newFileName, setNewFileName] = useState('');
  const [newProjectName, setNewProjectName] = useState('nova_cli_tool');
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const execTool = useCallback(
    async (tool_name: string, args: Record<string, unknown>, approved_destructive = false) => {
      const res = await fetch('/api/tools/execute', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ tool_name, args, approved_destructive }),
      });
      return res.json();
    },
    [token],
  );

  const refreshFiles = useCallback(async () => {
    const out = await execTool('file_ops', { action: 'list', path: '.' });
    if (out.status === 'ok') {
      setItems(out.result.items || []);
    }
  }, [execTool]);

  useEffect(() => {
    refreshFiles();
  }, [refreshFiles]);

  useEffect(() => {
    if (initialSnippet) {
      setCode(initialSnippet.code);
      setLanguage(
        initialSnippet.lang === 'js' || initialSnippet.lang === 'javascript' ? 'javascript' : 'python',
      );
    }
  }, [initialSnippet]);

  async function handleOpenFile(relPath: string) {
    const out = await execTool('file_ops', { action: 'read', path: relPath });
    if (out.status === 'ok') {
      setSelectedPath(relPath);
      setCode(out.result.content || '');
      if (relPath.endsWith('.js') || relPath.endsWith('.mjs')) {
        setLanguage('javascript');
      } else if (relPath.endsWith('.py')) {
        setLanguage('python');
      }
    }
  }

  async function handleSaveFile() {
    const out = await execTool('file_ops', {
      action: 'write',
      path: selectedPath,
      content: code,
    });
    if (out.status === 'ok') {
      setStatusMsg(`Saved ${selectedPath} (${out.result.bytes_written} bytes)`);
      refreshFiles();
    } else {
      setStatusMsg(`Error: ${out.error}`);
    }
  }

  async function handleCreateFile() {
    const clean = newFileName.trim();
    if (!clean) return;
    await execTool('file_ops', { action: 'write', path: clean, content: '# Created in NOVA Code Studio\n' });
    setSelectedPath(clean);
    setCode('# Created in NOVA Code Studio\n');
    setNewFileName('');
    refreshFiles();
  }

  async function handleDeleteFile(relPath: string) {
    await execTool('file_ops', { action: 'delete', path: relPath }, true);
    refreshFiles();
  }

  async function handleScaffoldProject() {
    const out = await execTool('project_gen', {
      project_name: newProjectName,
      template: language === 'javascript' ? 'web_app' : 'python_cli',
    });
    if (out.status === 'ok') {
      setStatusMsg(`Scaffolded ${out.result.project_dir}`);
      refreshFiles();
    }
  }

  async function handleRunSandbox() {
    setRunning(true);
    setTerminalOut('Running local subprocess...\n');
    try {
      const toolName = language === 'javascript' ? 'javascript_exec' : 'python_exec';
      const out = await execTool(toolName, { code });
      if (out.status === 'ok') {
        const res = out.result;
        setTerminalOut(
          `[Execution: ${res.execution_mode ?? 'local subprocess'} · Exit Code: ${res.exit_code}]\n\n` +
            (res.stdout ? `${res.stdout}\n` : '') +
            (res.stderr ? `STDERR:\n${res.stderr}` : ''),
        );
      } else {
        setTerminalOut(`ERROR: ${out.error}`);
      }
    } finally {
      setRunning(false);
    }
  }

  async function handleExportWorkspace() {
    const bundle: Record<string, string> = {};
    for (const item of items) {
      if (item.type === 'file' && item.size_bytes < 250_000) {
        const res = await execTool('file_ops', { action: 'read', path: item.path });
        if (res.status === 'ok') {
          bundle[item.path] = res.result.content;
        }
      }
    }
    const blob = new Blob([JSON.stringify({ project: 'nova_workspace', files: bundle }, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'nova_workspace_bundle.json';
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleImportBundle(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      if (parsed.files && typeof parsed.files === 'object') {
        for (const [p, content] of Object.entries(parsed.files)) {
          await execTool('file_ops', { action: 'write', path: p, content: String(content) });
        }
        setStatusMsg(`Imported ${Object.keys(parsed.files).length} files into workspace.`);
        refreshFiles();
      }
    } catch {
      setStatusMsg('Invalid project bundle JSON.');
    }
    e.target.value = '';
  }

  return (
    <div className="space-y-4">
      {/* Top Toolbar */}
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-lg font-bold">Coding Studio &amp; Local Runner</h1>
          <p className="text-xs text-slate-500">
            Create projects and edit files. Local subprocess execution is for trusted development code only; it is disabled in production by default.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <input
            type="text"
            value={newProjectName}
            onChange={(e) => setNewProjectName(e.target.value)}
            placeholder="project_name"
            className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono w-36"
          />
          <button
            type="button"
            onClick={handleScaffoldProject}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 dark:hover:bg-slate-700 font-medium cursor-pointer"
          >
            <FolderPlus className="w-3.5 h-3.5" />
            Scaffold Project
          </button>
          <button
            type="button"
            onClick={handleExportWorkspace}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 font-medium cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Export Bundle
          </button>
          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 font-medium cursor-pointer">
            <Upload className="w-3.5 h-3.5" />
            Import
            <input type="file" accept=".json" onChange={handleImportBundle} className="hidden" />
          </label>
        </div>
      </div>

      {statusMsg && (
        <div className="px-4 py-2 rounded bg-blue-50 dark:bg-blue-950 border border-blue-200 dark:border-blue-800 text-xs text-blue-800 dark:text-blue-200">
          {statusMsg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        {/* File Explorer */}
        <aside className="lg:col-span-3 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-3 space-y-3">
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={newFileName}
              onChange={(e) => setNewFileName(e.target.value)}
              placeholder="new_file.py"
              className="flex-1 px-2.5 py-1.5 text-xs rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
            />
            <button
              type="button"
              onClick={handleCreateFile}
              aria-label="Create file"
              className="p-1.5 rounded bg-blue-600 text-white cursor-pointer"
            >
              <FilePlus className="w-4 h-4" />
            </button>
          </div>

          <div className="space-y-1 max-h-[430px] overflow-y-auto text-xs font-mono">
            {items.filter((i) => i.type === 'file').length === 0 ? (
              <div className="text-slate-500 p-2">Workspace empty. Save or scaffold a file.</div>
            ) : (
              items
                .filter((i) => i.type === 'file')
                .map((f) => (
                  <div
                    key={f.path}
                    className={`flex items-center justify-between gap-2 px-2 py-1.5 rounded ${
                      selectedPath === f.path
                        ? 'bg-blue-600 text-white'
                        : 'hover:bg-slate-100 dark:hover:bg-slate-800'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => handleOpenFile(f.path)}
                      className="flex-1 text-left truncate cursor-pointer"
                    >
                      {f.path}
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteFile(f.path)}
                      aria-label="Delete file"
                      className="opacity-70 hover:opacity-100 cursor-pointer shrink-0"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                ))
            )}
          </div>
        </aside>

        {/* Code Editor & Sandbox Output */}
        <section className="lg:col-span-9 space-y-4">
          <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
            <div className="px-4 py-2.5 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3 text-xs font-mono">
                <input
                  type="text"
                  value={selectedPath}
                  onChange={(e) => setSelectedPath(e.target.value)}
                  className="px-2 py-1 rounded border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 font-semibold"
                />
                <select
                  value={language}
                  onChange={(e) => setLanguage(e.target.value as 'python' | 'javascript')}
                  className="px-2 py-1 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                >
                  <option value="python">Python 3.11 (-I isolated)</option>
                  <option value="javascript">Node.js (isolated)</option>
                </select>
              </div>

              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={handleSaveFile}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-slate-900 dark:bg-slate-800 text-white font-medium cursor-pointer"
                >
                  <Save className="w-3.5 h-3.5" />
                  Save File
                </button>
                <button
                  type="button"
                  onClick={handleRunSandbox}
                  disabled={running}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-700 text-white font-semibold cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  {running ? 'Executing...' : 'Run locally'}
                </button>
              </div>
            </div>

            <textarea
              value={code}
              onChange={(e) => setCode(e.target.value)}
              rows={13}
              spellCheck={false}
              className="w-full p-4 bg-slate-950 text-slate-100 font-mono text-xs leading-relaxed focus:outline-none"
            />
          </div>

          <div className="bg-slate-950 border border-slate-800 rounded-lg p-4">
            <div className="text-[11px] font-mono text-slate-400 mb-2">Local Execution Output</div>
            <pre className="text-xs font-mono text-emerald-300 whitespace-pre-wrap min-h-[100px] max-h-56 overflow-y-auto">
              {terminalOut || 'Click "Run locally" to execute trusted code in a temporary working directory.'}
            </pre>
          </div>
        </section>
      </div>
    </div>
  );
}
