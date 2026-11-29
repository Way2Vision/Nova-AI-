import { useEffect, useState } from 'react';
import { Check, Copy, FileCode2, FolderOpen, Play } from 'lucide-react';
import { REPO_TREE_DESIGN_NOTES } from '../data/architectureData';
import type { Phase1VerificationResult, RepoFileEntry, RepoFilePayload } from '../types/nova';

interface RepoExplorerViewProps {
  verification: Phase1VerificationResult | null;
  verifying: boolean;
  onRunVerify: () => void;
}

export function RepoExplorerView({
  verification,
  verifying,
  onRunVerify,
}: RepoExplorerViewProps) {
  const [files, setFiles] = useState<RepoFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('src/nova_core/config/schema.py');
  const [filePayload, setFilePayload] = useState<RepoFilePayload | null>(null);
  const [loadingTree, setLoadingTree] = useState(true);
  const [loadingFile, setLoadingFile] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    fetch('/api/repo/tree')
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data.files)) {
          setFiles(data.files);
        }
      })
      .finally(() => setLoadingTree(false));
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    setLoadingFile(true);
    fetch(`/api/repo/file?path=${encodeURIComponent(selectedPath)}`)
      .then((res) => res.json())
      .then((data) => {
        if (data.content !== undefined) {
          setFilePayload(data);
        }
      })
      .finally(() => setLoadingFile(false));
  }, [selectedPath]);

  function handleCopy() {
    if (!filePayload) return;
    navigator.clipboard.writeText(filePayload.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  }

  return (
    <div className="space-y-10">
      {/* Phase 1 Directory Layout + Live File Explorer */}
      <section className="space-y-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Phase 1 Repository &amp; Source Inspector
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-3xl">
            Complete executable Phase 1 codebase located in{' '}
            <code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">nova_ai/</code>.
            Select any file on the left to inspect its implementation directly from disk.
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 bg-white border border-slate-200 rounded-lg overflow-hidden">
          {/* File Tree Sidebar */}
          <aside className="lg:col-span-4 border-b lg:border-b-0 lg:border-r border-slate-200 bg-slate-50/70 max-h-[540px] overflow-y-auto">
            <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between text-xs font-semibold text-slate-700">
              <span className="flex items-center gap-2">
                <FolderOpen className="w-4 h-4 text-slate-500" />
                nova_ai/
              </span>
              <span className="font-mono tabular-nums text-slate-500">
                {files.length} files
              </span>
            </div>

            {loadingTree ? (
              <div className="p-4 space-y-2">
                {[1, 2, 3, 4, 5].map((n) => (
                  <div key={n} className="h-7 bg-slate-200/70 rounded animate-pulse" />
                ))}
              </div>
            ) : (
              <div className="p-2 space-y-0.5">
                {files.map((f) => {
                  const isActive = f.path === selectedPath;
                  return (
                    <button
                      key={f.path}
                      type="button"
                      onClick={() => setSelectedPath(f.path)}
                      className={`w-full text-left px-3 py-2 rounded text-xs font-mono flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                        isActive
                          ? 'bg-blue-600 text-white'
                          : 'text-slate-700 hover:bg-slate-200/70'
                      }`}
                    >
                      <span className="flex items-center gap-2 truncate">
                        <FileCode2 className="w-3.5 h-3.5 shrink-0 opacity-75" />
                        <span className="truncate">{f.path}</span>
                      </span>
                      <span
                        className={`tabular-nums shrink-0 text-[11px] ${
                          isActive ? 'text-blue-100' : 'text-slate-400'
                        }`}
                      >
                        {f.sizeBytes} B
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </aside>

          {/* Code Viewer */}
          <div className="lg:col-span-8 flex flex-col">
            <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between gap-4 bg-white">
              <div className="flex items-center gap-2 text-xs font-mono text-slate-700 truncate">
                <span className="font-semibold text-slate-900 truncate">
                  nova_ai/{selectedPath}
                </span>
                {filePayload && (
                  <span className="text-slate-400 shrink-0">
                    · {filePayload.lines} lines · {filePayload.bytes} bytes
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={handleCopy}
                disabled={!filePayload}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {copied ? (
                  <>
                    <Check className="w-3.5 h-3.5 text-emerald-600" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy
                  </>
                )}
              </button>
            </div>

            <div className="bg-slate-950 text-slate-100 p-4 overflow-auto max-h-[490px] text-xs font-mono leading-relaxed flex-1">
              {loadingFile ? (
                <div className="text-slate-400">Loading file contents...</div>
              ) : (
                <pre className="whitespace-pre">{filePayload?.content ?? ''}</pre>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Directory Responsibilities */}
      <section className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-4">
        {REPO_TREE_DESIGN_NOTES.map((item) => (
          <div key={item.path} className="bg-white border border-slate-200 rounded-lg p-4">
            <div className="font-mono text-xs font-semibold text-blue-700">{item.path}</div>
            <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">{item.purpose}</p>
          </div>
        ))}
      </section>

      {/* Live Unit Test Console Output */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Automated Unit Test Execution Log
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Executes <code className="font-mono">python3 -m unittest discover -s nova_ai/tests -t nova_ai -v</code>
            </p>
          </div>
          <button
            type="button"
            onClick={onRunVerify}
            disabled={verifying}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {verifying ? 'Running Tests...' : 'Re-run Automated Tests'}
          </button>
        </div>

        <pre className="bg-slate-950 text-emerald-300 rounded-md p-4 text-xs font-mono overflow-x-auto leading-relaxed">
          {verification?.testOutput || 'Click "Re-run Automated Tests" to execute Python unittest suite.'}
        </pre>
      </section>

      {/* Installation, Execution & Troubleshooting Guide */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <h2 className="text-base font-semibold text-slate-900">
            Installation &amp; Verification Commands
          </h2>
          <pre className="bg-slate-950 text-slate-100 rounded-md p-4 text-xs font-mono overflow-x-auto leading-relaxed">
{`# 1. Enter repository and create Python 3.11+ venv
cd nova_ai
python3 -m venv .venv
source .venv/bin/activate

# 2. Install PyTorch + Phase 1 dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"

# 3. Copy environment defaults
cp .env.example .env

# 4. Run Phase 1 verification & test suite
PYTHONPATH=src python3 -m nova_core.cli verify
PYTHONPATH=src python3 -m nova_core.cli doctor
PYTHONPATH=src:. python3 -m unittest discover -s tests -t . -v`}
          </pre>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <h2 className="text-base font-semibold text-slate-900">
            Troubleshooting Checklist
          </h2>
          <div className="space-y-3 text-xs text-slate-600 leading-relaxed">
            <div>
              <div className="font-semibold text-slate-900">
                1. ModuleNotFoundError: No module named &apos;nova_core&apos;
              </div>
              <p className="mt-0.5">
                Ensure you ran <code className="font-mono bg-slate-100 px-1 rounded">pip install -e &quot;.[dev]&quot;</code> or prefixed commands with{' '}
                <code className="font-mono bg-slate-100 px-1 rounded">PYTHONPATH=src</code>.
              </p>
            </div>
            <div>
              <div className="font-semibold text-slate-900">
                2. Start directory is not importable: &apos;tests&apos;
              </div>
              <p className="mt-0.5">
                When overriding <code className="font-mono bg-slate-100 px-1 rounded">PYTHONPATH</code>, include the repo root as well:{' '}
                <code className="font-mono bg-slate-100 px-1 rounded">PYTHONPATH=src:. python3 -m unittest discover -s tests -t . -v</code>.
              </p>
            </div>
            <div>
              <div className="font-semibold text-slate-900">
                3. PyTorch reports CUDA unavailable on GPU host
              </div>
              <p className="mt-0.5">
                Verify <code className="font-mono bg-slate-100 px-1 rounded">nvidia-smi</code> driver visibility, then reinstall the CUDA-matched PyTorch wheel before Phase 3 tensor tests.
              </p>
            </div>
            <div>
              <div className="font-semibold text-slate-900">
                4. ConfigValidationError on custom YAML/JSON
              </div>
              <p className="mt-0.5">
                Check that <code className="font-mono bg-slate-100 px-1 rounded">d_model % n_heads == 0</code>,{' '}
                <code className="font-mono bg-slate-100 px-1 rounded">n_heads % n_kv_heads == 0</code>, and{' '}
                <code className="font-mono bg-slate-100 px-1 rounded">head_dim</code> is even for RoPE.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
