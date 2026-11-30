import { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Cpu } from 'lucide-react';
import type { CheckpointInfo, ModelConfig, PresetBundle } from '../types/nova';

interface ModelsPanelProps {
  token: string;
  presets: PresetBundle[];
  activeCheckpoint: string;
  onCheckpointActivated: () => void;
}

interface DatasetMeta {
  name: string;
  license: string;
  domain?: string;
  examples?: number;
  file?: string;
  description: string;
}

export function ModelsPanel({
  token,
  presets,
  activeCheckpoint,
  onCheckpointActivated,
}: ModelsPanelProps) {
  const [configs, setConfigs] = useState<ModelConfig[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [datasets, setDatasets] = useState<Record<string, DatasetMeta>>({});

  const loadModels = useCallback(async () => {
    const res = await fetch('/api/models', { headers: { Authorization: `Bearer ${token}` } });
    if (res.ok) {
      const data = await res.json();
      setConfigs(data.configs || []);
      setCheckpoints(data.checkpoints || []);
      setDatasets(data.datasets || {});
    }
  }, [token]);

  useEffect(() => {
    loadModels();
  }, [loadModels]);

  async function activate(ckpt: CheckpointInfo) {
    const res = await fetch('/api/models/activate', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        checkpoint_path: ckpt.path,
        tokenizer_path: ckpt.tokenizer_path,
      }),
    });
    if (res.ok) onCheckpointActivated();
  }

  return (
    <div className="space-y-8">
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800 flex items-center gap-2">
          <Cpu className="w-4 h-4 text-blue-600" />
          <div>
            <h1 className="text-lg font-bold">Trained NOVA Model Checkpoints</h1>
            <p className="text-xs text-slate-500">
              Inspect candidate checkpoints. End-user chat uses only the separately published production release.
            </p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-500">
              <tr>
                <th className="py-3 px-4">Checkpoint</th>
                <th className="py-3 px-4 text-right">Steps</th>
                <th className="py-3 px-4 text-right">Loss</th>
                <th className="py-3 px-4 text-right">Size</th>
                <th className="py-3 px-4 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {checkpoints.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    No candidate checkpoints available yet. Start a run in Training Studio.
                  </td>
                </tr>
              ) : (
                checkpoints.map((c) => {
                  const active = c.path === activeCheckpoint;
                  return (
                    <tr key={c.path}>
                      <td className="py-3 px-4 font-mono">
                        <div className="font-semibold">{c.model_name}</div>
                        <div className="text-[11px] text-slate-500 truncate max-w-md">{c.path}</div>
                      </td>
                      <td className="py-3 px-4 text-right font-mono tabular-nums">{c.step}</td>
                      <td className="py-3 px-4 text-right font-mono tabular-nums">
                        {c.latest_loss !== null ? c.latest_loss.toFixed(4) : '—'}
                      </td>
                      <td className="py-3 px-4 text-right font-mono tabular-nums">{c.size_kb} KB</td>
                      <td className="py-3 px-4 text-right">
                        {active ? (
                          <span className="inline-flex items-center gap-1 text-emerald-600 font-semibold">
                            <CheckCircle2 className="w-4 h-4" />
                            Active
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => activate(c)}
                            className="px-3 py-1.5 rounded bg-blue-600 text-white font-semibold cursor-pointer"
                          >
                            Activate
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800">
          <h2 className="text-base font-bold">Curated Omni Training Datasets (General Q&amp;A, Advanced Math, English &amp; English–Telugu)</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Apache-2.0 datasets exported as JSONL under nova_ai/datasets/ and selectable in Training Studio.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-500">
              <tr>
                <th className="py-2.5 px-4">Dataset</th>
                <th className="py-2.5 px-4">Domain</th>
                <th className="py-2.5 px-4 text-right">Examples</th>
                <th className="py-2.5 px-4">JSONL Path</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {Object.entries(datasets).map(([id, meta]) => (
                <tr key={id}>
                  <td className="py-2.5 px-4">
                    <div className="font-semibold">{meta.name}</div>
                    <div className="text-[11px] text-slate-500">{meta.description}</div>
                  </td>
                  <td className="py-2.5 px-4 font-mono">{meta.domain || 'general'}</td>
                  <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                    {meta.examples ?? '—'}
                  </td>
                  <td className="py-2.5 px-4 font-mono text-[11px] text-slate-500">
                    {meta.file || 'in-memory'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="p-5 border-b border-slate-200 dark:border-slate-800">
          <h2 className="text-base font-bold">Available Transformer Architecture Presets</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-500">
              <tr>
                <th className="py-2.5 px-4">Config Name</th>
                <th className="py-2.5 px-4 text-right">Vocab</th>
                <th className="py-2.5 px-4 text-right">Layers</th>
                <th className="py-2.5 px-4 text-right">d_model</th>
                <th className="py-2.5 px-4 text-right">Heads (Q:KV)</th>
                <th className="py-2.5 px-4 text-right">Context</th>
                <th className="py-2.5 px-4 text-right">Params</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {configs.map((cfg) => {
                const preset = presets.find((p) => p.model.model_name === cfg.model_name);
                return (
                  <tr key={cfg.model_name}>
                    <td className="py-2.5 px-4 font-mono font-semibold">{cfg.model_name}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{cfg.vocab_size}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{cfg.n_layers}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{cfg.d_model}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                      {cfg.n_heads}:{cfg.n_kv_heads}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">{cfg.max_seq_len}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums">
                      {preset ? preset.estimate.total_params.toLocaleString() : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
