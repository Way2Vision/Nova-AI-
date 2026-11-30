import { CheckCircle2, Cpu, Play, ShieldCheck, Terminal, XCircle } from 'lucide-react';
import { ARCHITECTURE_LAYERS } from '../data/architectureData';
import type { Phase1VerificationResult, PresetBundle } from '../types/nova';

interface ArchitectureViewProps {
  verification: Phase1VerificationResult | null;
  verifying: boolean;
  verifyError: string | null;
  onRunVerify: () => void;
  presets: PresetBundle[];
  onNavigate: (tab: 'neural' | 'hardware' | 'repo' | 'roadmap') => void;
}

export function ArchitectureView({
  verification,
  verifying,
  verifyError,
  onRunVerify,
  presets,
  onNavigate,
}: ArchitectureViewProps) {
  const nanoPreset = presets[0];
  const system = verification?.verifyData?.system;
  const passedAll =
    verification !== null &&
    verification.verifyExitCode === 0 &&
    verification.testExitCode === 0 &&
    Boolean(verification.verifyData?.passed);

  return (
    <div className="space-y-12">
      {/* Hero / Executive Architectural Summary */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-7 flex flex-col justify-between bg-white border border-slate-200 rounded-lg p-8">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-slate-500">
              <span>NOVA AI Platform</span>
              <span aria-hidden="true">·</span>
              <span>Phase 1 Foundation</span>
              <span aria-hidden="true">·</span>
              <span>First-Principles PyTorch</span>
            </div>
            <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 leading-tight max-w-2xl">
              Independent general-purpose AI architecture, built from raw tensors upward.
            </h1>
            <p className="text-base text-slate-600 leading-relaxed max-w-2xl">
              NOVA AI separates model ownership from external commercial LLM APIs. Every layer—from
              the byte-level BPE tokenizer and causal Transformer weights to the agent tool
              registry, SQLite-backed account memory, source-indexed retrieval, and local tool
              runner—is engineered as an auditable, modular subsystem.
            </p>
          </div>

          <div className="mt-8 pt-6 border-t border-slate-200 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={onRunVerify}
              disabled={verifying}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-4 h-4" />
              {verifying ? 'Running Python Checks...' : 'Verify Phase 1 Environment'}
            </button>
            <button
              type="button"
              onClick={() => onNavigate('repo')}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-700 bg-slate-100 rounded-md hover:bg-slate-200 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Browse Phase 1 Source Code
            </button>
            <button
              type="button"
              onClick={() => onNavigate('neural')}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-200 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Inspect Transformer Math
            </button>
          </div>
        </div>

        {/* Right: Live Phase 1 Verification Readout */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-4 pb-4 border-b border-slate-200">
              <div className="flex items-center gap-2">
                <Terminal className="w-4 h-4 text-slate-600" />
                <h2 className="text-sm font-semibold text-slate-900">
                  Phase 1 Live Verification
                </h2>
              </div>
              {verification ? (
                <span
                  className={`inline-flex items-center gap-1.5 text-xs font-semibold ${
                    passedAll ? 'text-emerald-700' : 'text-rose-700'
                  }`}
                >
                  {passedAll ? (
                    <>
                      <CheckCircle2 className="w-4 h-4" />
                      All Checks Passed
                    </>
                  ) : (
                    <>
                      <XCircle className="w-4 h-4" />
                      Verification Failed
                    </>
                  )}
                </span>
              ) : (
                <span className="text-xs text-slate-500">
                  {verifying ? 'Executing...' : 'Awaiting run'}
                </span>
              )}
            </div>

            {verifyError && (
              <div className="mt-4 p-3 rounded-md bg-rose-50 border border-rose-200 text-xs text-rose-800">
                {verifyError}
              </div>
            )}

            {verifying && !verification && (
              <div className="mt-4 space-y-3">
                {[1, 2, 3, 4].map((item) => (
                  <div
                    key={item}
                    className="h-9 bg-slate-100 rounded animate-pulse"
                  />
                ))}
              </div>
            )}

            {verification?.verifyData && (
              <div className="mt-4 divide-y divide-slate-100">
                {verification.verifyData.checks.map((chk) => (
                  <div
                    key={chk.name}
                    className="py-2.5 flex items-start justify-between gap-4 text-xs"
                  >
                    <div>
                      <div className="font-mono font-medium text-slate-800">
                        {chk.name}
                      </div>
                      <div className="text-slate-500 mt-0.5">{chk.detail}</div>
                    </div>
                    <span
                      className={`font-mono font-semibold shrink-0 ${
                        chk.passed ? 'text-emerald-700' : 'text-rose-700'
                      }`}
                    >
                      {chk.passed ? 'PASS' : 'FAIL'}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {system && (
            <div className="mt-6 pt-4 border-t border-slate-200 grid grid-cols-2 gap-3 text-xs">
              <div>
                <div className="text-slate-500">Python Runtime</div>
                <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {system.python_version} ({system.platform_machine})
                </div>
              </div>
              <div>
                <div className="text-slate-500">Host Compute</div>
                <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  {system.cpu_cores} vCPU · {system.ram_total_gib ?? '—'} GiB RAM
                </div>
              </div>
              <div>
                <div className="text-slate-500">PyTorch / Accelerator</div>
                <div className="font-mono font-medium text-slate-900 mt-0.5">
                  {system.torch_installed
                    ? `${system.torch_version} (${system.recommended_device})`
                    : 'Stdlib verified · PyTorch via pip'}
                </div>
              </div>
              <div>
                <div className="text-slate-500">Unit Test Suite</div>
                <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                  Exit {verification?.testExitCode} · {verification?.testDurationMs} ms
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Full-Width Key Architectural Anchor Strip */}
      <section className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs font-medium text-slate-500">Initial Starter Model</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {nanoPreset
              ? `${(nanoPreset.estimate.total_params / 1_000_000).toFixed(2)}M`
              : '15.73M'}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            nova-nano-15m · 6 layers · GQA 6:2
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs font-medium text-slate-500">Starter Training RAM</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            {nanoPreset
              ? `${nanoPreset.estimate.total_training_vram_gib.toFixed(3)} GiB`
              : '0.525 GiB'}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Runs on CPU or 4 GB entry GPU
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs font-medium text-slate-500">Core Dependencies</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            0 External LLMs
          </div>
          <div className="text-xs text-slate-500 mt-1">
            No mandatory OpenAI, Gemini, or Claude
          </div>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs font-medium text-slate-500">Delivery Plan</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-slate-900 mt-1">
            16 Phases
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Phase 1 complete · 11 tests passing
          </div>
        </div>
      </section>

      {/* System Architecture Topology */}
      <section className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <h2 className="text-2xl font-bold tracking-tight text-slate-900">
              Six-Layer Independent Platform Architecture
            </h2>
            <p className="text-sm text-slate-600 mt-1 max-w-2xl">
              Each subsystem has explicit interfaces and security boundaries so the model,
              training loop, agent runtime, and deployment target evolve independently.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500 shrink-0">
            <ShieldCheck className="w-4 h-4 text-blue-600" />
            <span>Security &amp; provider isolation built in</span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {ARCHITECTURE_LAYERS.map((layer) => (
            <article
              key={layer.id}
              className="bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between gap-2 text-xs text-slate-500 mb-2">
                  <span className="font-mono font-semibold text-blue-600">
                    Layer {layer.index}
                  </span>
                  <span>{layer.ownership}</span>
                </div>
                <h3 className="text-lg font-semibold text-slate-900">{layer.title}</h3>
                <p className="text-xs font-medium text-slate-500 mt-1">{layer.subtitle}</p>

                <ul className="mt-4 space-y-2">
                  {layer.components.map((comp) => (
                    <li
                      key={comp}
                      className="text-sm text-slate-700 flex items-start gap-2.5 leading-snug"
                    >
                      <span
                        className="w-1.5 h-1.5 rounded-full bg-slate-400 mt-1.5 shrink-0"
                        aria-hidden="true"
                      />
                      <span>{comp}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="mt-5 pt-4 border-t border-slate-100 text-xs text-slate-600 leading-relaxed">
                <span className="font-semibold text-slate-800">Why this design: </span>
                {layer.designRationale}
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Non-Negotiable Architecture Principles */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex items-center gap-2 mb-4">
          <Cpu className="w-4 h-4 text-blue-600" />
          <h2 className="text-base font-semibold text-slate-900">
            Core Engineering Guarantees
          </h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 text-sm text-slate-600">
          <div>
            <h3 className="font-semibold text-slate-900 mb-1">
              Genuine From-Scratch Weights
            </h3>
            <p className="leading-relaxed">
              No wrapper disguised as a custom AI. NOVA AI trains its own BPE vocabulary and
              randomly initialized PyTorch Transformer parameters on provenance-verified corpora.
            </p>
          </div>
          <div>
            <h3 className="font-semibold text-slate-900 mb-1">
              Honest Benchmark Discipline
            </h3>
            <p className="leading-relaxed">
              Small starter models validate the architecture and training math—they are never
              claimed to rival frontier models without reproducible benchmark evidence.
            </p>
          </div>
          <div>
            <h3 className="font-semibold text-slate-900 mb-1">
              Local &amp; Private Cloud Parity
            </h3>
            <p className="leading-relaxed">
              A single ModelProvider contract lets the application run offline on local
              checkpoints or scale to a private GPU server with zero UI/agent rewrites.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
