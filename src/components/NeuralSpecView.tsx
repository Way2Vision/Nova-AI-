import { useState } from 'react';
import { NEURAL_COMPONENTS } from '../data/architectureData';
import type { PresetBundle } from '../types/nova';

interface NeuralSpecViewProps {
  presets: PresetBundle[];
}

export function NeuralSpecView({ presets }: NeuralSpecViewProps) {
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [batchSize, setBatchSize] = useState(4);
  const [seqLen, setSeqLen] = useState(256);

  const active = presets[selectedIdx];
  const m = active?.model;

  const headDim = m ? Math.floor(m.d_model / m.n_heads) : 64;
  const kvDim = m ? m.n_kv_heads * headDim : 128;
  const gqaRatio = m ? Math.floor(m.n_heads / m.n_kv_heads) : 3;
  const clampedSeq = m ? Math.min(seqLen, m.max_seq_len) : seqLen;

  return (
    <div className="space-y-10">
      {/* Header & Interactive Tensor Controls */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-slate-900">
              Causal Decoder-Only Transformer Specification
            </h1>
            <p className="text-sm text-slate-600 mt-1 max-w-2xl">
              Select a NOVA model tier and batch dimensions to inspect exact tensor shapes as
              tokens flow from input IDs to next-token vocabulary logits.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg shrink-0">
            {presets.map((p, idx) => (
              <button
                key={p.model.model_name}
                type="button"
                onClick={() => {
                  setSelectedIdx(idx);
                  setSeqLen(Math.min(seqLen, p.model.max_seq_len));
                }}
                className={`px-3 py-1.5 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedIdx === idx
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {p.model.model_name}
              </button>
            ))}
          </div>
        </div>

        {m && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-4 border-t border-slate-200">
            <div>
              <div className="flex items-center justify-between text-xs mb-2">
                <label htmlFor="batch-slider" className="font-medium text-slate-700">
                  Micro-Batch Size (B)
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  B = {batchSize}
                </span>
              </div>
              <input
                id="batch-slider"
                type="range"
                min={1}
                max={32}
                step={1}
                value={batchSize}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full accent-blue-600 cursor-pointer"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-2">
                <label htmlFor="seq-slider" className="font-medium text-slate-700">
                  Sequence Length (T, max {m.max_seq_len})
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  T = {clampedSeq}
                </span>
              </div>
              <input
                id="seq-slider"
                type="range"
                min={64}
                max={m.max_seq_len}
                step={64}
                value={clampedSeq}
                onChange={(e) => setSeqLen(Number(e.target.value))}
                className="w-full accent-blue-600 cursor-pointer"
              />
            </div>
          </div>
        )}
      </section>

      {/* Interactive Transformer Block Dataflow SVG */}
      {m && (
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Live Forward-Pass Tensor Shapes ({m.model_name})
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                L={m.n_layers} layers · d_model={m.d_model} · {m.n_heads} Q heads ·{' '}
                {m.n_kv_heads} KV heads (GQA {gqaRatio}:1) · head_dim={headDim} · d_ff={m.d_ff}
              </p>
            </div>
            <span className="text-xs font-mono text-slate-600">
              Precision: {m.precision} · {m.tie_word_embeddings ? 'Tied LM Head' : 'Untied LM Head'}
            </span>
          </div>

          <div className="overflow-x-auto">
            <svg
              viewBox="0 0 1120 330"
              className="w-full min-w-[820px] h-auto"
              role="img"
              aria-label="NOVA AI Decoder-Only Transformer Tensor Flow"
            >
              <defs>
                <marker
                  id="arrow"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
                </marker>
              </defs>

              {/* Step 1: Token IDs */}
              <rect x="16" y="105" width="145" height="90" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
              <text x="88" y="132" textAnchor="middle" fontSize="11" fontWeight="600" fill="#0F172A">
                1. Token IDs
              </text>
              <text x="88" y="154" textAnchor="middle" fontSize="11" fontFamily="IBM Plex Mono, monospace" fill="#2563EB">
                ({batchSize}, {clampedSeq})
              </text>
              <text x="88" y="175" textAnchor="middle" fontSize="10" fill="#64748B">
                int64 in [0, {m.vocab_size - 1}]
              </text>

              <line x1="161" y1="150" x2="195" y2="150" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />

              {/* Step 2: Embedding */}
              <rect x="198" y="105" width="160" height="90" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
              <text x="278" y="132" textAnchor="middle" fontSize="11" fontWeight="600" fill="#0F172A">
                2. Token Embedding
              </text>
              <text x="278" y="154" textAnchor="middle" fontSize="11" fontFamily="IBM Plex Mono, monospace" fill="#2563EB">
                ({batchSize}, {clampedSeq}, {m.d_model})
              </text>
              <text x="278" y="175" textAnchor="middle" fontSize="10" fill="#64748B">
                E: ({m.vocab_size}, {m.d_model})
              </text>

              <line x1="358" y1="150" x2="392" y2="150" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />

              {/* Transformer Block Container (Nx) */}
              <rect x="395" y="24" width="445" height="270" rx="8" fill="#F1F5F9" stroke="#94A3B8" strokeDasharray="4 3" />
              <text x="412" y="47" fontSize="11" fontWeight="700" fill="#0F172A">
                3. Transformer Decoder Block × {m.n_layers} layers
              </text>

              {/* Attention Sub-block */}
              <rect x="415" y="64" width="200" height="206" rx="6" fill="#FFFFFF" stroke="#CBD5E1" />
              <text x="515" y="88" textAnchor="middle" fontSize="11" fontWeight="600" fill="#0F172A">
                Pre-RMSNorm + Causal GQA
              </text>
              <text x="515" y="112" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#334155">
                Q: ({batchSize}, {m.n_heads}, {clampedSeq}, {headDim})
              </text>
              <text x="515" y="130" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#334155">
                K/V: ({batchSize}, {m.n_kv_heads}, {clampedSeq}, {headDim})
              </text>
              <text x="515" y="152" textAnchor="middle" fontSize="10" fill="#2563EB" fontWeight="600">
                + RoPE (theta={m.rope_theta})
              </text>
              <text x="515" y="174" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#475569">
                Scores: ({batchSize}, {m.n_heads}, {clampedSeq}, {clampedSeq})
              </text>
              <text x="515" y="196" textAnchor="middle" fontSize="10" fill="#64748B">
                KV dim={kvDim} · Causal Mask
              </text>
              <rect x="430" y="218" width="170" height="36" rx="4" fill="#EFF6FF" stroke="#BFDBFE" />
              <text x="515" y="240" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#1D4ED8">
                + Residual ({batchSize}, {clampedSeq}, {m.d_model})
              </text>

              <line x1="615" y1="165" x2="635" y2="165" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />

              {/* SwiGLU FFN Sub-block */}
              <rect x="638" y="64" width="184" height="206" rx="6" fill="#FFFFFF" stroke="#CBD5E1" />
              <text x="730" y="88" textAnchor="middle" fontSize="11" fontWeight="600" fill="#0F172A">
                Pre-RMSNorm + SwiGLU
              </text>
              <text x="730" y="114" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#334155">
                W_gate: ({m.d_model} → {m.d_ff})
              </text>
              <text x="730" y="134" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#334155">
                W_up: ({m.d_model} → {m.d_ff})
              </text>
              <text x="730" y="156" textAnchor="middle" fontSize="10" fill="#2563EB" fontWeight="600">
                SiLU(gate) * up
              </text>
              <text x="730" y="178" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#334155">
                W_down: ({m.d_ff} → {m.d_model})
              </text>
              <rect x="648" y="218" width="164" height="36" rx="4" fill="#EFF6FF" stroke="#BFDBFE" />
              <text x="730" y="240" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#1D4ED8">
                + Residual ({batchSize}, {clampedSeq}, {m.d_model})
              </text>

              <line x1="840" y1="150" x2="874" y2="150" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />

              {/* Step 4: Final Norm + LM Head */}
              <rect x="877" y="95" width="225" height="110" rx="6" fill="#0F172A" />
              <text x="989" y="122" textAnchor="middle" fontSize="11" fontWeight="600" fill="#F8FAFC">
                4. RMSNorm + LM Head
              </text>
              <text x="989" y="146" textAnchor="middle" fontSize="11" fontFamily="IBM Plex Mono, monospace" fill="#93C5FD">
                ({batchSize}, {clampedSeq}, {m.vocab_size})
              </text>
              <text x="989" y="170" textAnchor="middle" fontSize="10" fill="#CBD5E1">
                fp32 logits → Cross-Entropy
              </text>
              <text x="989" y="188" textAnchor="middle" fontSize="10" fill="#94A3B8">
                Next-token prediction
              </text>
            </svg>
          </div>
        </section>
      )}

      {/* Mathematical Breakdown & Beginner-Friendly Decisions */}
      <section className="space-y-4">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-slate-900">
            Mathematical Operations &amp; Architectural Decisions
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Each component is chosen for training stability, hardware efficiency, and transparent
            PyTorch implementation.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {NEURAL_COMPONENTS.map((item) => (
            <div
              key={item.id}
              className="bg-white border border-slate-200 rounded-lg p-6 space-y-3"
            >
              <h3 className="text-base font-semibold text-slate-900">{item.name}</h3>

              <div className="bg-slate-900 text-slate-100 rounded-md px-3.5 py-2.5 text-xs font-mono overflow-x-auto">
                <div>{item.equation}</div>
                <div className="text-slate-400 mt-1">Shapes: {item.tensorFlow}</div>
              </div>

              <p className="text-sm text-slate-700 leading-relaxed">
                {item.beginnerExplanation}
              </p>
              <p className="text-xs text-slate-600 pt-2 border-t border-slate-100 leading-relaxed">
                <span className="font-semibold text-slate-800">Engineering rationale: </span>
                {item.engineeringChoice}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
