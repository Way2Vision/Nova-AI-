import { useEffect, useState } from 'react';
import { AlertTriangle, Calculator } from 'lucide-react';
import type { HardwareEstimate, ModelConfig, ParameterBreakdown, PresetBundle, TrainConfig } from '../types/nova';

interface HardwareViewProps {
  presets: PresetBundle[];
}

export function HardwareView({ presets }: HardwareViewProps) {
  const [selectedPresetIdx, setSelectedPresetIdx] = useState(0);
  const [modelCfg, setModelCfg] = useState<ModelConfig | null>(presets[0]?.model ?? null);
  const [trainCfg, setTrainCfg] = useState<TrainConfig | null>(presets[0]?.train ?? null);

  const [customEstimate, setCustomEstimate] = useState<HardwareEstimate | null>(
    presets[0]?.estimate ?? null,
  );
  const [customBreakdown, setCustomBreakdown] = useState<ParameterBreakdown | null>(
    presets[0]?.breakdown ?? null,
  );
  const [validationError, setValidationError] = useState<string | null>(null);
  const [calculating, setCalculating] = useState(false);

  useEffect(() => {
    if (presets.length > 0 && !modelCfg) {
      setModelCfg(presets[0].model);
      setTrainCfg(presets[0].train);
      setCustomEstimate(presets[0].estimate);
      setCustomBreakdown(presets[0].breakdown);
    }
  }, [presets, modelCfg]);

  async function runEstimate(nextModel: ModelConfig, nextTrain: TrainConfig) {
    setCalculating(true);
    setValidationError(null);
    try {
      const res = await fetch('/api/phase1/estimate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model: nextModel, train: nextTrain }),
      });
      const data = await res.json();
      if (!res.ok || !data.valid) {
        setValidationError(data.error ?? 'Configuration invariant failed.');
      } else {
        setCustomEstimate(data.estimate);
        setCustomBreakdown(data.breakdown);
      }
    } catch {
      setValidationError('Unable to reach Python hardware estimator API.');
    } finally {
      setCalculating(false);
    }
  }

  function loadPreset(idx: number) {
    setSelectedPresetIdx(idx);
    const p = presets[idx];
    if (!p) return;
    setModelCfg(p.model);
    setTrainCfg(p.train);
    setCustomEstimate(p.estimate);
    setCustomBreakdown(p.breakdown);
    setValidationError(null);
  }

  const totalVram = customEstimate?.total_training_vram_gib || 1;
  const segments = customEstimate
    ? [
        { label: 'Weights', value: customEstimate.weights_gib, color: 'bg-blue-600' },
        { label: 'Gradients', value: customEstimate.gradients_gib, color: 'bg-sky-500' },
        { label: 'AdamW States', value: customEstimate.optimizer_states_gib, color: 'bg-slate-800' },
        { label: 'Activations', value: customEstimate.activations_gib, color: 'bg-amber-500' },
        { label: 'CUDA Overhead', value: customEstimate.cuda_overhead_gib, color: 'bg-slate-400' },
      ]
    : [];

  return (
    <div className="space-y-10">
      {/* Preset Scaling Matrix */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="p-6 border-b border-slate-200">
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Model Configurations &amp; Exact Hardware Requirements
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-3xl">
            Every figure below is computed directly by Python{' '}
            <code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">
              nova_core.hardware.estimator
            </code>{' '}
            including fp32 AdamW optimizer states, activation memory, and Chinchilla-optimal
            (20× parameters) token budgets.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <th className="py-3 px-4 font-semibold">Model Preset</th>
                <th className="py-3 px-4 font-semibold text-right">Parameters</th>
                <th className="py-3 px-4 font-semibold text-right">Layers / Dim</th>
                <th className="py-3 px-4 font-semibold text-right">Training VRAM</th>
                <th className="py-3 px-4 font-semibold text-right">KV Cache / Seq</th>
                <th className="py-3 px-4 font-semibold text-right">Chinchilla Tokens</th>
                <th className="py-3 px-4 font-semibold">Required Hardware</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {presets.map((p, idx) => (
                <tr
                  key={p.model.model_name}
                  className={`hover:bg-slate-50 transition-colors ${
                    selectedPresetIdx === idx ? 'bg-blue-50/50' : ''
                  }`}
                >
                  <td className="py-3 px-4 font-mono font-semibold text-slate-900 whitespace-nowrap">
                    <button
                      type="button"
                      onClick={() => loadPreset(idx)}
                      className="text-left hover:text-blue-600 cursor-pointer"
                    >
                      {p.model.model_name}
                    </button>
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-800 whitespace-nowrap">
                    {(p.estimate.total_params / 1_000_000).toFixed(2)}M
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-600 whitespace-nowrap">
                    {p.model.n_layers}L / {p.model.d_model}d
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right font-semibold text-slate-900 whitespace-nowrap">
                    {p.estimate.total_training_vram_gib.toFixed(2)} GiB
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-600 whitespace-nowrap">
                    {p.estimate.kv_cache_per_seq_mib.toFixed(1)} MiB
                  </td>
                  <td className="py-3 px-4 font-mono tabular-nums text-right text-slate-600 whitespace-nowrap">
                    {(p.estimate.chinchilla_optimal_tokens / 1_000_000_000).toFixed(2)}B
                  </td>
                  <td className="py-3 px-4 text-slate-700">{p.estimate.recommended_gpu_tier}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Interactive Python-Backed Hardware Simulator */}
      {modelCfg && trainCfg && (
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Controls */}
          <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
            <div className="flex items-center justify-between gap-2 pb-3 border-b border-slate-200">
              <div className="flex items-center gap-2">
                <Calculator className="w-4 h-4 text-blue-600" />
                <h2 className="text-base font-semibold text-slate-900">
                  Interactive Resource Simulator
                </h2>
              </div>
              <span className="text-xs font-mono text-slate-500">
                {calculating ? 'Calculating...' : 'Python validated'}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-4 text-xs">
              <label className="space-y-1">
                <span className="block font-medium text-slate-700">Layers (n_layers)</span>
                <input
                  type="number"
                  min={1}
                  max={80}
                  value={modelCfg.n_layers}
                  onChange={(e) => {
                    const next = { ...modelCfg, n_layers: Number(e.target.value) };
                    setModelCfg(next);
                    runEstimate(next, trainCfg);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1">
                <span className="block font-medium text-slate-700">Hidden Dim (d_model)</span>
                <input
                  type="number"
                  min={64}
                  step={64}
                  value={modelCfg.d_model}
                  onChange={(e) => {
                    const next = { ...modelCfg, d_model: Number(e.target.value) };
                    setModelCfg(next);
                    runEstimate(next, trainCfg);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1">
                <span className="block font-medium text-slate-700">Query Heads (n_heads)</span>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={modelCfg.n_heads}
                  onChange={(e) => {
                    const next = { ...modelCfg, n_heads: Number(e.target.value) };
                    setModelCfg(next);
                    runEstimate(next, trainCfg);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1">
                <span className="block font-medium text-slate-700">KV Heads (GQA)</span>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={modelCfg.n_kv_heads}
                  onChange={(e) => {
                    const next = { ...modelCfg, n_kv_heads: Number(e.target.value) };
                    setModelCfg(next);
                    runEstimate(next, trainCfg);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1">
                <span className="block font-medium text-slate-700">Micro-Batch Size</span>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={trainCfg.micro_batch_size}
                  onChange={(e) => {
                    const next = { ...trainCfg, micro_batch_size: Number(e.target.value) };
                    setTrainCfg(next);
                    runEstimate(modelCfg, next);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded font-mono tabular-nums"
                />
              </label>

              <label className="space-y-1">
                <span className="block font-medium text-slate-700">Train Seq Len</span>
                <input
                  type="number"
                  min={64}
                  step={64}
                  value={trainCfg.seq_len}
                  onChange={(e) => {
                    const next = { ...trainCfg, seq_len: Number(e.target.value) };
                    setTrainCfg(next);
                    runEstimate(modelCfg, next);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded font-mono tabular-nums"
                />
              </label>
            </div>

            <div className="grid grid-cols-2 gap-4 text-xs pt-2">
              <label className="space-y-1">
                <span className="block font-medium text-slate-700">Mixed Precision</span>
                <select
                  value={trainCfg.mixed_precision}
                  onChange={(e) => {
                    const next = {
                      ...trainCfg,
                      mixed_precision: e.target.value as TrainConfig['mixed_precision'],
                    };
                    setTrainCfg(next);
                    runEstimate(modelCfg, next);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded bg-white font-mono"
                >
                  <option value="fp32">fp32 (4 bytes)</option>
                  <option value="bf16">bf16 (2 bytes)</option>
                  <option value="fp16">fp16 (2 bytes)</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="block font-medium text-slate-700">Target Device</span>
                <select
                  value={trainCfg.device}
                  onChange={(e) => {
                    const next = {
                      ...trainCfg,
                      device: e.target.value as TrainConfig['device'],
                    };
                    setTrainCfg(next);
                    runEstimate(modelCfg, next);
                  }}
                  className="w-full px-3 py-2 border border-slate-300 rounded bg-white font-mono"
                >
                  <option value="cpu">cpu</option>
                  <option value="cuda">cuda</option>
                  <option value="mps">mps</option>
                </select>
              </label>
            </div>

            <label className="flex items-center justify-between pt-2 text-xs font-medium text-slate-700 cursor-pointer">
              <span>Activation Checkpointing (trades ~25% speed for lower VRAM)</span>
              <input
                type="checkbox"
                checked={trainCfg.activation_checkpointing}
                onChange={(e) => {
                  const next = { ...trainCfg, activation_checkpointing: e.target.checked };
                  setTrainCfg(next);
                  runEstimate(modelCfg, next);
                }}
                className="w-4 h-4 accent-blue-600"
              />
            </label>

            {validationError && (
              <div className="p-3 rounded-md bg-rose-50 border border-rose-200 flex items-start gap-2 text-xs text-rose-800">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{validationError}</span>
              </div>
            )}
          </div>

          {/* Memory Breakdown Output */}
          {customEstimate && customBreakdown && (
            <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-6">
              <div className="flex flex-wrap items-baseline justify-between gap-4 pb-4 border-b border-slate-200">
                <div>
                  <div className="text-xs font-medium text-slate-500">
                    Estimated Training Footprint
                  </div>
                  <div className="text-3xl font-bold font-mono tabular-nums text-slate-900 mt-1">
                    {customEstimate.total_training_vram_gib.toFixed(3)} GiB
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs font-medium text-slate-500">Recommended Hardware</div>
                  <div className="text-sm font-semibold text-blue-700 mt-1">
                    {customEstimate.recommended_gpu_tier}
                  </div>
                </div>
              </div>

              {/* Stacked Memory Distribution Bar */}
              <div className="space-y-2">
                <div className="h-4 w-full rounded bg-slate-100 overflow-hidden flex">
                  {segments.map((seg) => {
                    const pct = Math.max(0, (seg.value / totalVram) * 100);
                    return (
                      <div
                        key={seg.label}
                        className={`${seg.color} h-full`}
                        style={{ width: `${pct}%` }}
                        title={`${seg.label}: ${seg.value.toFixed(3)} GiB`}
                      />
                    );
                  })}
                </div>
                <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-600">
                  {segments.map((seg) => (
                    <div key={seg.label} className="flex items-center gap-1.5">
                      <span className={`w-2.5 h-2.5 rounded-sm ${seg.color}`} />
                      <span>{seg.label}:</span>
                      <span className="font-mono tabular-nums font-semibold text-slate-900">
                        {seg.value.toFixed(3)} GiB
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Exact Parameter Breakdown Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 pt-4 border-t border-slate-200 text-xs">
                <div>
                  <div className="text-slate-500">Total Parameters</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {customBreakdown.total_params.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Token Embeddings</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {customBreakdown.token_embeddings.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Attention / Layer</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {customBreakdown.attention_per_layer.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">SwiGLU FFN / Layer</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {customBreakdown.ffn_per_layer.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">FLOPs / Training Step</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {customEstimate.flops_per_step.toExponential(2)}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Inference Weights</div>
                  <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
                    {customEstimate.inference_weights_gib.toFixed(3)} GiB
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
