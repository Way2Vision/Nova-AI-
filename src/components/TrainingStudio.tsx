import { useCallback, useEffect, useState, type ChangeEvent, type FormEvent } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowUpCircle,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  GitCompare,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  Sliders,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';
import type {
  CheckpointInfo,
  DatasetCatalogEntry,
  EvalReport,
  FeasibilityResult,
  HardwareProbe,
  ModelConfig,
  ModelVersion,
  PresetBundle,
  ScheduledTask,
  TrainingJob,
  TrainingMetric,
} from '../types/nova';

interface TrainingStudioProps {
  token: string;
  presets: PresetBundle[];
  activeCheckpoint: string;
  onCheckpointActivated: () => void;
}

type StudioTab = 'train' | 'datasets' | 'finetune' | 'evals';

function LossChart({ metrics }: { metrics: TrainingMetric[] }) {
  if (metrics.length === 0) {
    return (
      <div className="h-52 flex items-center justify-center border border-dashed border-slate-300 dark:border-slate-700 rounded-md text-xs text-slate-500">
        Start a training run to stream live cross-entropy loss curves.
      </div>
    );
  }

  const width = 640;
  const height = 210;
  const pad = 32;

  const losses = metrics.flatMap((m) =>
    m.val_loss !== null ? [m.train_loss, m.val_loss] : [m.train_loss],
  );
  const minLoss = Math.max(0, Math.min(...losses) * 0.95);
  const maxLoss = Math.max(minLoss + 0.1, Math.max(...losses) * 1.05);
  const maxStep = Math.max(1, metrics[metrics.length - 1].step);

  const sx = (step: number) =>
    pad + ((step / maxStep) * (width - pad * 2));
  const sy = (val: number) =>
    height - pad - (((val - minLoss) / (maxLoss - minLoss)) * (height - pad * 2));

  const trainPath = metrics
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${sx(m.step).toFixed(1)} ${sy(m.train_loss).toFixed(1)}`)
    .join(' ');

  const valPoints = metrics.filter((m) => m.val_loss !== null);
  const valPath = valPoints
    .map((m, i) => `${i === 0 ? 'M' : 'L'} ${sx(m.step).toFixed(1)} ${sy(m.val_loss!).toFixed(1)}`)
    .join(' ');

  return (
    <div className="space-y-2">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-52 bg-slate-950 rounded-md">
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#334155" />
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#334155" />
        <text x={pad + 6} y={pad + 10} fontSize="10" fill="#94A3B8" fontFamily="IBM Plex Mono">
          {maxLoss.toFixed(2)}
        </text>
        <text x={pad + 6} y={height - pad - 4} fontSize="10" fill="#94A3B8" fontFamily="IBM Plex Mono">
          {minLoss.toFixed(2)}
        </text>
        <path d={trainPath} fill="none" stroke="#3B82F6" strokeWidth="2.2" />
        {valPath && <path d={valPath} fill="none" stroke="#F59E0B" strokeWidth="2" strokeDasharray="4 3" />}
        {valPoints.map((m) => (
          <circle
            key={m.step}
            cx={sx(m.step)}
            cy={sy(m.val_loss!)}
            r="3"
            fill="#F59E0B"
          />
        ))}
      </svg>
      <div className="flex items-center gap-6 text-xs text-slate-600 dark:text-slate-400">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-blue-500 inline-block" />
          Train Loss
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-amber-500 inline-block" />
          Validation Loss
        </span>
      </div>
    </div>
  );
}

export function TrainingStudio({
  token,
  presets,
  activeCheckpoint,
  onCheckpointActivated,
}: TrainingStudioProps) {
  const [studioTab, setStudioTab] = useState<StudioTab>('train');

  const [modelConfigs, setModelConfigs] = useState<ModelConfig[]>([]);
  const [datasets, setDatasets] = useState<Record<string, { name: string; license: string; description: string }>>({});
  const [datasetCatalog, setDatasetCatalog] = useState<DatasetCatalogEntry[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointInfo[]>([]);
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [selectedJob, setSelectedJob] = useState<TrainingJob | null>(null);
  const [hardware, setHardware] = useState<HardwareProbe | null>(null);
  const [feasibility, setFeasibility] = useState<FeasibilityResult | null>(null);

  // Pretraining form
  const [selectedModelName, setSelectedModelName] = useState('nova-omni-curriculum');
  const [datasetId, setDatasetId] = useState('nova_chatgpt_omni_curriculum');
  const [runName, setRunName] = useState('nova-omni-run-1');
  const [maxSteps, setMaxSteps] = useState(20);
  const [learningRate, setLearningRate] = useState(0.006);
  const [seqLen, setSeqLen] = useState(32);
  const [batchSize, setBatchSize] = useState(2);
  const [gradAccum, setGradAccum] = useState(1);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  // Dataset Manager state
  const [dsIdInput, setDsIdInput] = useState('custom_domain_corpus');
  const [dsNameInput, setDsNameInput] = useState('Custom Instruction Corpus');
  const [dsLicenseInput, setDsLicenseInput] = useState('Apache-2.0');
  const [dsRawContent, setDsRawContent] = useState('');
  const [dsUrlInput, setDsUrlInput] = useState('');
  const [dsUrlMaxRecords, setDsUrlMaxRecords] = useState(100);
  const [previewData, setPreviewData] = useState<{ dataset: DatasetCatalogEntry; samples: string[] } | null>(null);
  const [ingestingDs, setIngestingDs] = useState(false);

  // Fine-Tuning (SFT / LoRA) & Scheduler state
  const [sftBaseCkpt, setSftBaseCkpt] = useState('');
  const [sftDatasetId, setSftDatasetId] = useState('nova_chatgpt_omni_curriculum');
  const [sftSteps, setSftSteps] = useState(6);
  const [sftLr, setSftLr] = useState(0.003);
  const [sftUseLora, setSftUseLora] = useState(true);
  const [sftLoraRank, setSftLoraRank] = useState(4);
  const [runningSft, setRunningSft] = useState(false);
  const [schedules, setSchedules] = useState<ScheduledTask[]>([]);
  const [schedName, setSchedName] = useState('Daily Knowledge Refresh & Eval');
  const [schedInterval, setSchedInterval] = useState('daily');
  const [runningCycle, setRunningCycle] = useState(false);

  // Evaluations & Registry state
  const [evalReports, setEvalReports] = useState<EvalReport[]>([]);
  const [modelVersions, setModelVersions] = useState<ModelVersion[]>([]);
  const [runningEval, setRunningEval] = useState(false);
  const [compareBaselineId, setCompareBaselineId] = useState('');
  const [compareCandidateId, setCompareCandidateId] = useState('');
  const [comparison, setComparison] = useState<{
    score_delta_pct: number;
    loss_delta: number;
    recommend_promote: boolean;
    reason: string;
  } | null>(null);

  const refreshData = useCallback(async () => {
    const [modelsRes, jobsRes, dsRes, evalRes, schedRes] = await Promise.all([
      fetch('/api/models', { headers: { Authorization: `Bearer ${token}` } }),
      fetch('/api/train/jobs', { headers: { Authorization: `Bearer ${token}` } }),
      fetch('/api/datasets', { headers: { Authorization: `Bearer ${token}` } }),
      fetch('/api/evals', { headers: { Authorization: `Bearer ${token}` } }),
      fetch('/api/schedules', { headers: { Authorization: `Bearer ${token}` } }),
    ]);

    if (modelsRes.ok) {
      const mData = await modelsRes.json();
      setModelConfigs(mData.configs || []);
      setDatasets(mData.datasets || {});
      const ckpts = (mData.checkpoints || []) as CheckpointInfo[];
      setCheckpoints(ckpts);
      if (mData.hardware) setHardware(mData.hardware);
      if (!sftBaseCkpt && (activeCheckpoint || ckpts[0]?.path)) {
        setSftBaseCkpt(activeCheckpoint || ckpts[0]?.path || '');
      }
    }
    if (dsRes.ok) {
      const dData = await dsRes.json();
      setDatasetCatalog(dData.datasets || []);
    }
    if (evalRes.ok) {
      const eData = await evalRes.json();
      const reps = (eData.reports || []) as EvalReport[];
      setEvalReports(reps);
      setModelVersions(eData.versions || []);
      if (reps.length >= 2) {
        setCompareCandidateId((prev) => prev || reps[0].id);
        setCompareBaselineId((prev) => prev || reps[1].id);
      } else if (reps.length === 1) {
        setCompareCandidateId((prev) => prev || reps[0].id);
      }
    }
    if (schedRes.ok) {
      const sData = await schedRes.json();
      setSchedules(sData.tasks || []);
    }
    if (jobsRes.ok) {
      const jData = await jobsRes.json();
      const list = (jData.jobs || []) as TrainingJob[];
      setJobs(list);
      if (list.length > 0) {
        const targetId = selectedJob?.id || list[0].id;
        const detailRes = await fetch(`/api/train/jobs/${targetId}`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        if (detailRes.ok) {
          const detailData = await detailRes.json();
          setSelectedJob(detailData.job);
        }
      }
    }
  }, [token, selectedJob?.id, activeCheckpoint, sftBaseCkpt]);

  useEffect(() => {
    refreshData();
  }, [refreshData]);

  // Live feasibility check whenever model or hyperparameters change
  useEffect(() => {
    const mCfg =
      modelConfigs.find((c) => c.model_name === selectedModelName) ||
      presets.find((p) => p.model.model_name === selectedModelName)?.model;
    if (!mCfg) return;
    let cancelled = false;
    fetch('/api/train/feasibility', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        model_config: mCfg,
        train_config: {
          run_name: runName || `${selectedModelName}-run`,
          seed: 42,
          device: 'auto',
          micro_batch_size: batchSize,
          grad_accum_steps: gradAccum,
          seq_len: Math.min(seqLen, mCfg.max_seq_len),
          max_steps: maxSteps,
          learning_rate: learningRate,
          min_learning_rate: learningRate * 0.1,
          weight_decay: 0.05,
          beta1: 0.9,
          beta2: 0.95,
          grad_clip: 1.0,
          warmup_steps: Math.max(1, Math.floor(maxSteps * 0.15)),
          activation_checkpointing: false,
          mixed_precision: 'fp32',
          checkpoint_interval: Math.max(2, Math.floor(maxSteps / 2)),
          eval_interval: Math.max(2, Math.floor(maxSteps / 4)),
        },
      }),
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!cancelled && data) setFeasibility(data);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [selectedModelName, batchSize, gradAccum, seqLen, maxSteps, learningRate, modelConfigs, presets, runName, token]);

  // Poll live metrics while any job is running
  useEffect(() => {
    if (!selectedJob || !['running', 'pending'].includes(selectedJob.status)) return;
    const timer = setInterval(async () => {
      const res = await fetch(`/api/train/jobs/${selectedJob.id}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.ok) {
        const data = await res.json();
        setSelectedJob(data.job);
        if (!['running', 'pending'].includes(data.job.status)) {
          refreshData();
        }
      }
    }, 900);
    return () => clearInterval(timer);
  }, [selectedJob, token, refreshData]);

  async function handleStartTraining() {
    setErrorMsg(null);
    setStatusMsg(null);
    setStarting(true);
    try {
      const mCfg =
        modelConfigs.find((c) => c.model_name === selectedModelName) ||
        presets.find((p) => p.model.model_name === selectedModelName)?.model;
      if (!mCfg) throw new Error('Select a valid model configuration.');

      const trainConfig = {
        run_name: runName.trim() || `${selectedModelName}-run`,
        seed: 42,
        device: 'cpu',
        micro_batch_size: batchSize,
        grad_accum_steps: gradAccum,
        seq_len: Math.min(seqLen, mCfg.max_seq_len),
        max_steps: maxSteps,
        learning_rate: learningRate,
        min_learning_rate: learningRate * 0.1,
        weight_decay: 0.05,
        beta1: 0.9,
        beta2: 0.95,
        grad_clip: 1.0,
        warmup_steps: Math.max(1, Math.floor(maxSteps * 0.15)),
        activation_checkpointing: false,
        mixed_precision: 'fp32',
        checkpoint_interval: Math.max(2, Math.floor(maxSteps / 2)),
        eval_interval: Math.max(2, Math.floor(maxSteps / 4)),
      };

      const res = await fetch('/api/train/jobs', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          model_config: mCfg,
          train_config: trainConfig,
          dataset_id: datasetId,
          backend: 'auto',
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Failed to launch training');
      setSelectedJob(data.job);
      refreshData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to start training');
    } finally {
      setStarting(false);
    }
  }

  async function handleControl(jobId: string, signal: 'paused' | 'stopped' | 'running') {
    const res = await fetch(`/api/train/jobs/${jobId}/control`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ signal }),
    });
    if (res.ok) {
      const data = await res.json();
      setSelectedJob(data.job);
      refreshData();
    }
  }

  async function handleActivateCheckpoint(ckpt: CheckpointInfo) {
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
    if (res.ok) {
      onCheckpointActivated();
      refreshData();
    }
  }

  async function handleDatasetFileUpload(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setDsRawContent(await file.text());
    const cleanId = file.name.replace(/\.[^.]+$/, '').toLowerCase().replace(/[^a-z0-9_]+/g, '_');
    setDsIdInput(cleanId || 'uploaded_dataset');
    setDsNameInput(file.name);
    e.target.value = '';
  }

  async function handleIngestDatasetText(e: FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setIngestingDs(true);
    try {
      const res = await fetch('/api/datasets/ingest', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          dataset_id: dsIdInput,
          name: dsNameInput,
          license: dsLicenseInput,
          raw_content: dsRawContent,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Dataset ingestion failed');
      setStatusMsg(
        `Ingested dataset '${data.dataset.id}' (${data.dataset.record_count} kept, ${data.dataset.dedup_count} deduped, ${data.dataset.pii_redacted_count} PII scrubbed).`,
      );
      setDsRawContent('');
      await refreshData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Dataset ingestion failed');
    } finally {
      setIngestingDs(false);
    }
  }

  async function handleDownloadDatasetUrl(e: FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setIngestingDs(true);
    try {
      const res = await fetch('/api/datasets/download', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          dataset_id: dsIdInput,
          name: dsNameInput,
          url: dsUrlInput,
          license: dsLicenseInput,
          max_records: dsUrlMaxRecords,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Remote dataset download failed');
      setStatusMsg(`Downloaded & cleaned '${data.dataset.id}' (${data.dataset.record_count} records).`);
      setDsUrlInput('');
      await refreshData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Remote dataset download failed');
    } finally {
      setIngestingDs(false);
    }
  }

  async function handlePreviewDataset(id: string) {
    const res = await fetch(`/api/datasets/${encodeURIComponent(id)}/preview`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (res.ok) {
      setPreviewData(await res.json());
    }
  }

  async function handleDeleteDataset(id: string) {
    setErrorMsg(null);
    const res = await fetch(`/api/datasets/${encodeURIComponent(id)}`, {
      method: 'DELETE',
      headers: { Authorization: `Bearer ${token}` },
    });
    const data = await res.json();
    if (!res.ok) {
      setErrorMsg(data.error || 'Delete failed');
    } else {
      if (previewData?.dataset.id === id) setPreviewData(null);
      await refreshData();
    }
  }

  async function handleRunSft(e: FormEvent) {
    e.preventDefault();
    setErrorMsg(null);
    setStatusMsg(null);
    setRunningSft(true);
    try {
      const baseCheckpoint = sftBaseCkpt || activeCheckpoint;
      if (sftUseLora && !baseCheckpoint.toLowerCase().endsWith('.pt')) {
        throw new Error(
          'True LoRA adapters require a PyTorch .pt checkpoint. For a pure-Python CPU checkpoint, uncheck LoRA to run full SFT, or train/load a PyTorch checkpoint on a GPU host.',
        );
      }
      const ckptObj = checkpoints.find((c) => c.path === sftBaseCkpt);
      const res = await fetch('/api/train/finetune', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          base_checkpoint: sftBaseCkpt || activeCheckpoint,
          tokenizer_path: ckptObj?.tokenizer_path || '',
          dataset_id: sftDatasetId,
          steps: sftSteps,
          learning_rate: sftLr,
          use_lora: sftUseLora,
          lora_rank: sftLoraRank,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Fine-tuning failed');
      setStatusMsg(
        `${data.summary.train_type.toUpperCase()} fine-tune completed (${data.summary.steps_completed} steps, loss ${data.summary.latest_loss}, val ${data.summary.latest_val_loss}).`,
      );
      await refreshData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Fine-tuning failed');
    } finally {
      setRunningSft(false);
    }
  }

  async function handleCreateSchedule(e: FormEvent) {
    e.preventDefault();
    const res = await fetch('/api/schedules', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        name: schedName,
        interval: schedInterval,
        tool_name: 'continuous_learning_cycle',
      }),
    });
    if (res.ok) {
      await refreshData();
    }
  }

  async function handleRunScheduledCycle() {
    setErrorMsg(null);
    setStatusMsg(null);
    setRunningCycle(true);
    try {
      const res = await fetch('/api/schedules/run-cycle', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ run_feedback_sft: true, run_eval: true }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Maintenance cycle failed');
      const refCount = data.knowledge_refresh?.refreshed?.length ?? 0;
      const tuned = data.preference_tuning ? `Preference SFT loss ${data.preference_tuning.latest_loss}` : 'No consented feedback pending';
      setStatusMsg(`Cycle completed: ${refCount} web sources refreshed · ${tuned}.`);
      await refreshData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Maintenance cycle failed');
    } finally {
      setRunningCycle(false);
    }
  }

  async function handleRunEval(ckptPath?: string) {
    setErrorMsg(null);
    setStatusMsg(null);
    setRunningEval(true);
    try {
      const ckptObj = checkpoints.find((c) => c.path === (ckptPath || activeCheckpoint));
      const res = await fetch('/api/evals/run', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          checkpoint_path: ckptPath || activeCheckpoint,
          tokenizer_path: ckptObj?.tokenizer_path || '',
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Evaluation failed');
      setStatusMsg(
        `Evaluated ${data.report.model_name}: score ${data.report.overall_score}% · ppl ${data.report.perplexity} · gate ${data.report.passed_gate ? 'PASSED' : 'BLOCKED'}.`,
      );
      await refreshData();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Evaluation failed');
    } finally {
      setRunningEval(false);
    }
  }

  async function handleCompareEvals() {
    if (!compareBaselineId || !compareCandidateId) return;
    setErrorMsg(null);
    const res = await fetch('/api/evals/compare', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({
        baseline_report_id: compareBaselineId,
        candidate_report_id: compareCandidateId,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      setErrorMsg(data.error || 'Comparison failed');
    } else {
      setComparison(data.comparison);
    }
  }

  async function handlePromote(checkpointPath: string) {
    setErrorMsg(null);
    setStatusMsg(null);
    const res = await fetch('/api/models/promote', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify({ checkpoint_path: checkpointPath, auto_eval: true }),
    });
    const data = await res.json();
    if (!res.ok) {
      setErrorMsg(data.error || 'Promotion blocked');
    } else {
      setStatusMsg(`Promoted ${data.promoted.model_name} to Production (Eval ${data.evaluation.overall_score}%).`);
      onCheckpointActivated();
      await refreshData();
    }
  }

  async function handleRollback() {
    setErrorMsg(null);
    setStatusMsg(null);
    const res = await fetch('/api/models/rollback', {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}` },
    });
    const data = await res.json();
    if (!res.ok) {
      setErrorMsg(data.error || 'Rollback failed');
    } else {
      setStatusMsg(`Rolled back production model to ${data.production.model_name}.`);
      onCheckpointActivated();
      await refreshData();
    }
  }

  return (
    <div className="space-y-6">
      {/* Hardware Probe & Sub-Navigation Strip */}
      <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4 text-xs">
          <div className="flex items-center gap-2 font-semibold text-slate-900 dark:text-slate-100">
            <Cpu className="w-4 h-4 text-blue-600" />
            <span>Runtime Probe:</span>
          </div>
          {hardware ? (
            <div className="flex flex-wrap items-center gap-3 font-mono text-slate-600 dark:text-slate-300">
              <span>{hardware.cpu_cores} vCPU</span>
              <span>·</span>
              <span>RAM {hardware.ram_avail_gb}/{hardware.ram_total_gb} GB</span>
              <span>·</span>
              <span>Disk {hardware.disk_free_gb} GB free</span>
              <span>·</span>
              <span>{hardware.cuda_available ? `GPU ${hardware.gpu_name} (${hardware.gpu_vram_total_gb} GB)` : hardware.gpu_name}</span>
              <span>·</span>
              <span className="text-blue-600 dark:text-blue-400 font-semibold">{hardware.active_backend}</span>
            </div>
          ) : (
            <span className="text-xs text-slate-500">Probing hardware...</span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {(
            [
              { id: 'train', label: 'Pretrain & Monitor', icon: Activity },
              { id: 'datasets', label: 'Datasets & Provenance', icon: Database },
              { id: 'finetune', label: 'SFT / LoRA & Scheduler', icon: Sliders },
              { id: 'evals', label: 'Evaluations & Registry', icon: ShieldCheck },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon;
            const active = studioTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setStudioTab(tab.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md font-medium cursor-pointer transition-colors ${
                  active
                    ? 'bg-slate-900 dark:bg-blue-600 text-white'
                    : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>
      </section>

      {(statusMsg || errorMsg) && (
        <div className="space-y-2">
          {statusMsg && (
            <div className="p-3 rounded-md bg-emerald-50 dark:bg-emerald-950/40 border border-emerald-200 dark:border-emerald-800 text-xs text-emerald-700 dark:text-emerald-300">
              {statusMsg}
            </div>
          )}
          {errorMsg && (
            <div className="p-3 rounded-md bg-rose-50 dark:bg-rose-950 border border-rose-200 dark:border-rose-800 text-xs text-rose-700 dark:text-rose-300">
              {errorMsg}
            </div>
          )}
        </div>
      )}

      {studioTab === 'train' && (
        <>
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* Training Configuration Panel */}
            <section className="lg:col-span-4 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4">
              <div>
                <h1 className="text-lg font-bold">Model Training Configuration</h1>
                <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                  Executes real Python training with BPE tokenization, AdamW, and saved checkpoints.
                </p>
              </div>

              <div className="space-y-3 text-xs">
                <label className="block space-y-1">
                  <span className="font-medium">Model Architecture</span>
                  <select
                    value={selectedModelName}
                    onChange={(e) => setSelectedModelName(e.target.value)}
                    className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  >
                    {modelConfigs.map((c) => (
                      <option key={c.model_name} value={c.model_name}>
                        {c.model_name} ({c.n_layers}L / {c.d_model}d)
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block space-y-1">
                  <span className="font-medium">Training Dataset</span>
                  <select
                    value={datasetId}
                    onChange={(e) => setDatasetId(e.target.value)}
                    className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                  >
                    {Object.entries(datasets).map(([id, meta]) => (
                      <option key={id} value={id}>
                        {meta.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="block space-y-1">
                  <span className="font-medium">Run Name</span>
                  <input
                    type="text"
                    value={runName}
                    onChange={(e) => setRunName(e.target.value)}
                    className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  />
                </label>

                <div className="grid grid-cols-2 gap-3">
                  <label className="space-y-1">
                    <span className="font-medium">Max Steps</span>
                    <input
                      type="number"
                      min={4}
                      max={500}
                      value={maxSteps}
                      onChange={(e) => setMaxSteps(Number(e.target.value))}
                      className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
                    />
                  </label>

                  <label className="space-y-1">
                    <span className="font-medium">Learning Rate</span>
                    <input
                      type="number"
                      step="0.001"
                      min={0.0001}
                      max={0.05}
                      value={learningRate}
                      onChange={(e) => setLearningRate(Number(e.target.value))}
                      className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
                    />
                  </label>

                  <label className="space-y-1">
                    <span className="font-medium">Seq Length</span>
                    <input
                      type="number"
                      min={16}
                      max={512}
                      step={8}
                      value={seqLen}
                      onChange={(e) => setSeqLen(Number(e.target.value))}
                      className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
                    />
                  </label>

                  <label className="space-y-1">
                    <span className="font-medium">Micro-Batch / Accum</span>
                    <div className="grid grid-cols-2 gap-1.5">
                      <input
                        type="number"
                        min={1}
                        max={16}
                        value={batchSize}
                        onChange={(e) => setBatchSize(Number(e.target.value))}
                        className="w-full px-2 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
                      />
                      <input
                        type="number"
                        min={1}
                        max={8}
                        value={gradAccum}
                        onChange={(e) => setGradAccum(Number(e.target.value))}
                        className="w-full px-2 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono tabular-nums"
                      />
                    </div>
                  </label>
                </div>
              </div>

              {feasibility && !feasibility.feasible && (
                <div className="p-3 rounded bg-amber-50 dark:bg-amber-950/50 border border-amber-300 dark:border-amber-800 text-xs text-amber-900 dark:text-amber-200 space-y-1.5">
                  <div className="font-semibold flex items-center gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                    Hardware Limit Warning ({feasibility.total_params.toLocaleString()} params · {feasibility.estimated_vram_gib.toFixed(2)} GiB)
                  </div>
                  {feasibility.warnings.map((w, i) => (
                    <div key={i}>{w}</div>
                  ))}
                  {feasibility.recommended_override && (
                    <div className="font-mono text-[11px] pt-1">
                      Recommended: {String(feasibility.recommended_override.model_name || selectedModelName)} ({String(feasibility.recommended_override.reason || 'reduce batch/seq')})
                    </div>
                  )}
                </div>
              )}

              <button
                type="button"
                onClick={handleStartTraining}
                disabled={starting || (feasibility ? !feasibility.feasible : false)}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-blue-600 hover:bg-blue-700 rounded-md disabled:opacity-50 cursor-pointer"
              >
                <Play className="w-4 h-4" />
                {starting ? 'Launching Python Worker...' : 'Start Training Run'}
              </button>
            </section>

            {/* Live Monitor & Loss Chart */}
            <section className="lg:col-span-8 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-4 pb-3 border-b border-slate-200 dark:border-slate-800">
                <div>
                  <h2 className="text-base font-semibold">
                    {selectedJob ? `${selectedJob.run_name} (${selectedJob.model_name})` : 'Training Telemetry'}
                  </h2>
                  <div className="text-xs text-slate-500 font-mono mt-0.5">
                    {selectedJob
                      ? `Status: ${selectedJob.status.toUpperCase()} · Step ${selectedJob.current_step}/${selectedJob.max_steps} · Backend: ${selectedJob.backend}`
                      : 'No training job selected'}
                  </div>
                </div>

                {selectedJob && (
                  <div className="flex items-center gap-2">
                    {selectedJob.status === 'running' && (
                      <>
                        <button
                          type="button"
                          onClick={() => handleControl(selectedJob.id, 'paused')}
                          className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium bg-amber-100 text-amber-900 rounded cursor-pointer"
                        >
                          <Pause className="w-3.5 h-3.5" />
                          Pause
                        </button>
                        <button
                          type="button"
                          onClick={() => handleControl(selectedJob.id, 'stopped')}
                          className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium bg-rose-100 text-rose-900 rounded cursor-pointer"
                        >
                          <Square className="w-3.5 h-3.5" />
                          Stop
                        </button>
                      </>
                    )}
                    {selectedJob.status === 'paused' && (
                      <button
                        type="button"
                        onClick={() => handleControl(selectedJob.id, 'running')}
                        className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium bg-emerald-600 text-white rounded cursor-pointer"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        Resume
                      </button>
                    )}
                  </div>
                )}
              </div>

              {selectedJob?.error_message && (
                <div className="p-3 rounded bg-rose-50 dark:bg-rose-950 border border-rose-200 dark:border-rose-800 text-xs text-rose-700 dark:text-rose-300 font-mono">
                  {selectedJob.error_message}
                </div>
              )}

              {selectedJob && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                  <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                    <div className="text-slate-500">Progress</div>
                    <div className="text-lg font-bold font-mono tabular-nums mt-0.5">
                      {selectedJob.current_step} / {selectedJob.max_steps}
                    </div>
                  </div>
                  <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                    <div className="text-slate-500">Train Loss</div>
                    <div className="text-lg font-bold font-mono tabular-nums mt-0.5">
                      {selectedJob.latest_loss !== null ? selectedJob.latest_loss.toFixed(4) : '—'}
                    </div>
                  </div>
                  <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                    <div className="text-slate-500">Validation Loss</div>
                    <div className="text-lg font-bold font-mono tabular-nums mt-0.5">
                      {selectedJob.latest_val_loss !== null ? selectedJob.latest_val_loss.toFixed(4) : '—'}
                    </div>
                  </div>
                  <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800">
                    <div className="text-slate-500">Latest Tok/s</div>
                    <div className="text-lg font-bold font-mono tabular-nums mt-0.5">
                      {selectedJob.metrics && selectedJob.metrics.length > 0
                        ? selectedJob.metrics[selectedJob.metrics.length - 1].tokens_per_sec
                        : '—'}
                    </div>
                  </div>
                </div>
              )}

              <LossChart metrics={selectedJob?.metrics || []} />
            </section>
          </div>

          {/* Checkpoint Comparison & Run History */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
              <div className="p-4 border-b border-slate-200 dark:border-slate-800">
                <h3 className="text-sm font-semibold">Saved Checkpoints &amp; Model Versions</h3>
              </div>
              <div className="overflow-x-auto max-h-72 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-500">
                    <tr>
                      <th className="py-2.5 px-3">Model</th>
                      <th className="py-2.5 px-3 text-right">Step</th>
                      <th className="py-2.5 px-3 text-right">Loss</th>
                      <th className="py-2.5 px-3 text-right">Size</th>
                      <th className="py-2.5 px-3 text-right">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {checkpoints.length === 0 ? (
                      <tr>
                        <td colSpan={5} className="py-6 text-center text-slate-500">
                          No checkpoints saved yet. Run a training job above.
                        </td>
                      </tr>
                    ) : (
                      checkpoints.map((ckpt) => {
                        const isActive = ckpt.path === activeCheckpoint;
                        return (
                          <tr key={ckpt.path}>
                            <td className="py-2.5 px-3 font-mono font-medium">{ckpt.model_name}</td>
                            <td className="py-2.5 px-3 text-right font-mono tabular-nums">{ckpt.step}</td>
                            <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                              {ckpt.latest_loss !== null ? ckpt.latest_loss.toFixed(4) : '—'}
                            </td>
                            <td className="py-2.5 px-3 text-right font-mono tabular-nums">{ckpt.size_kb} KB</td>
                            <td className="py-2.5 px-3 text-right">
                              {isActive ? (
                                <span className="inline-flex items-center gap-1 text-emerald-600 font-semibold">
                                  <CheckCircle2 className="w-3.5 h-3.5" />
                                  Active
                                </span>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => handleActivateCheckpoint(ckpt)}
                                  className="px-2.5 py-1 rounded bg-slate-900 dark:bg-blue-600 text-white font-medium cursor-pointer"
                                >
                                  Load Model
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
            </div>

            <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
              <div className="p-4 border-b border-slate-200 dark:border-slate-800">
                <h3 className="text-sm font-semibold">Training Job History</h3>
              </div>
              <div className="divide-y divide-slate-100 dark:divide-slate-800 max-h-72 overflow-y-auto">
                {jobs.length === 0 ? (
                  <div className="p-6 text-xs text-center text-slate-500">No training jobs yet.</div>
                ) : (
                  jobs.map((j) => (
                    <button
                      key={j.id}
                      type="button"
                      onClick={async () => {
                        const res = await fetch(`/api/train/jobs/${j.id}`, {
                          headers: { Authorization: `Bearer ${token}` },
                        });
                        if (res.ok) setSelectedJob((await res.json()).job);
                      }}
                      className="w-full text-left px-4 py-3 hover:bg-slate-50 dark:hover:bg-slate-800/50 flex items-center justify-between gap-4 text-xs cursor-pointer"
                    >
                      <div>
                        <div className="font-semibold">{j.run_name}</div>
                        <div className="text-slate-500 font-mono">
                          {j.model_name} · {j.dataset_id}
                        </div>
                      </div>
                      <div className="text-right font-mono tabular-nums">
                        <div className="font-semibold uppercase">{j.status}</div>
                        <div className="text-slate-500">
                          {j.current_step}/{j.max_steps} steps
                        </div>
                      </div>
                    </button>
                  ))
                )}
              </div>
            </div>
          </section>
        </>
      )}

      {studioTab === 'datasets' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Upload Custom Dataset */}
            <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-base font-semibold">Ingest Custom Training Dataset</h2>
                  <p className="text-slate-500">
                    Validates open license, scrubs PII, SHA-256 deduplicates, tags language, and creates 80/10/10 splits.
                  </p>
                </div>
                <label className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 cursor-pointer shrink-0">
                  <Upload className="w-3.5 h-3.5" />
                  Load JSONL/TXT
                  <input type="file" accept=".txt,.jsonl,.json" onChange={handleDatasetFileUpload} className="hidden" />
                </label>
              </div>

              <form onSubmit={handleIngestDatasetText} className="space-y-2.5">
                <div className="grid grid-cols-3 gap-2">
                  <input
                    type="text"
                    value={dsIdInput}
                    onChange={(e) => setDsIdInput(e.target.value)}
                    placeholder="dataset_id"
                    className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                    required
                  />
                  <input
                    type="text"
                    value={dsNameInput}
                    onChange={(e) => setDsNameInput(e.target.value)}
                    placeholder="Display Name"
                    className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                    required
                  />
                  <input
                    type="text"
                    value={dsLicenseInput}
                    onChange={(e) => setDsLicenseInput(e.target.value)}
                    placeholder="License (Apache-2.0, MIT, CC-BY-4.0)"
                    className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                    required
                  />
                </div>
                <textarea
                  rows={5}
                  value={dsRawContent}
                  onChange={(e) => setDsRawContent(e.target.value)}
                  placeholder={'Paste training examples (one line or JSONL {"question":"...","answer":"..."} per line)...'}
                  className="w-full p-2.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  required
                />
                <button
                  type="submit"
                  disabled={ingestingDs}
                  className="px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded font-semibold cursor-pointer disabled:opacity-50"
                >
                  {ingestingDs ? 'Processing...' : 'Clean, Split & Register Dataset'}
                </button>
              </form>
            </section>

            {/* Download Permitted Hugging Face / Open Dataset URL */}
            <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-3 text-xs">
              <div>
                <h2 className="text-base font-semibold">Download Open-License Dataset URL</h2>
                <p className="text-slate-500">
                  Pulls JSON/JSONL/TXT rows from allowlisted repositories (datasets-server.huggingface.co, huggingface.co, raw.githubusercontent.com).
                </p>
              </div>
              <form onSubmit={handleDownloadDatasetUrl} className="space-y-2.5">
                <input
                  type="url"
                  value={dsUrlInput}
                  onChange={(e) => setDsUrlInput(e.target.value)}
                  placeholder="https://datasets-server.huggingface.co/rows?dataset=tatsu-lab/alpaca&config=default&split=train&offset=0&length=50"
                  className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  required
                />
                <div className="grid grid-cols-3 gap-2">
                  <input
                    type="text"
                    value={dsIdInput}
                    onChange={(e) => setDsIdInput(e.target.value)}
                    placeholder="dataset_id"
                    className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                    required
                  />
                  <input
                    type="text"
                    value={dsLicenseInput}
                    onChange={(e) => setDsLicenseInput(e.target.value)}
                    placeholder="Apache-2.0 / MIT"
                    className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                    required
                  />
                  <input
                    type="number"
                    min={5}
                    max={500}
                    value={dsUrlMaxRecords}
                    onChange={(e) => setDsUrlMaxRecords(Number(e.target.value))}
                    className="px-2.5 py-1.5 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  />
                </div>
                <button
                  type="submit"
                  disabled={ingestingDs}
                  className="px-4 py-2 bg-slate-900 dark:bg-blue-600 text-white rounded font-semibold cursor-pointer disabled:opacity-50"
                >
                  {ingestingDs ? 'Downloading...' : 'Download & Validate Dataset'}
                </button>
              </form>

              {previewData && (
                <div className="mt-3 p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 space-y-2 max-h-52 overflow-y-auto">
                  <div className="font-semibold flex justify-between">
                    <span>Preview: {previewData.dataset.name} ({previewData.dataset.version})</span>
                    <button
                      type="button"
                      onClick={() => setPreviewData(null)}
                      className="text-slate-400 hover:text-slate-700 cursor-pointer"
                    >
                      Close
                    </button>
                  </div>
                  {previewData.samples.map((s, idx) => (
                    <div key={idx} className="p-2 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 font-mono text-[11px] whitespace-pre-wrap">
                      {s.slice(0, 260)}
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          {/* Dataset Provenance Catalog Table */}
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
            <div className="p-4 border-b border-slate-200 dark:border-slate-800">
              <h3 className="text-sm font-semibold">Registered Dataset Catalog &amp; Provenance ({datasetCatalog.length})</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-2.5 px-3">Dataset</th>
                    <th className="py-2.5 px-3">Source &amp; License</th>
                    <th className="py-2.5 px-3">Lang / Ver</th>
                    <th className="py-2.5 px-3 text-right">Records</th>
                    <th className="py-2.5 px-3 text-right">Dedup / PII</th>
                    <th className="py-2.5 px-3 text-right">80/10/10 Split</th>
                    <th className="py-2.5 px-3 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {datasetCatalog.map((d) => (
                    <tr key={d.id}>
                      <td className="py-2.5 px-3">
                        <div className="font-semibold">{d.name}</div>
                        <div className="font-mono text-[11px] text-slate-500">{d.id}</div>
                      </td>
                      <td className="py-2.5 px-3">
                        <div>{d.source}</div>
                        <div className="font-mono text-[11px] text-slate-500">{d.license}</div>
                      </td>
                      <td className="py-2.5 px-3 font-mono">{d.language} · {d.version}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">{d.record_count}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {d.dedup_count} / {d.pii_redacted_count}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {d.split_counts.train ?? 0}/{d.split_counts.val ?? 0}/{d.split_counts.test ?? 0}
                      </td>
                      <td className="py-2.5 px-3 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => handlePreviewDataset(d.id)}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 cursor-pointer"
                          >
                            <Eye className="w-3 h-3" />
                            Preview
                          </button>
                          {d.created_by && (
                            <button
                              type="button"
                              onClick={() => handleDeleteDataset(d.id)}
                              className="text-rose-500 hover:text-rose-700 cursor-pointer"
                              aria-label="Delete custom dataset"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {studioTab === 'finetune' && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* SFT & LoRA Fine-Tuning */}
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4 text-xs">
            <div>
              <h2 className="text-base font-semibold">Supervised Fine-Tuning (SFT &amp; LoRA)</h2>
              <p className="text-slate-500 mt-0.5">
                Adapt an existing pretrained checkpoint using LoRA low-rank Q/V/O attention projection updates or full instruction SFT.
              </p>
            </div>
            <form onSubmit={handleRunSft} className="space-y-3">
              <label className="block space-y-1">
                <span className="font-medium">Base Checkpoint</span>
                <select
                  value={sftBaseCkpt}
                  onChange={(e) => setSftBaseCkpt(e.target.value)}
                  className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                >
                  {checkpoints.map((c) => (
                    <option key={c.path} value={c.path}>
                      {c.model_name} (step {c.step})
                    </option>
                  ))}
                </select>
              </label>

              <label className="block space-y-1">
                <span className="font-medium">Instruction Dataset</span>
                <select
                  value={sftDatasetId}
                  onChange={(e) => setSftDatasetId(e.target.value)}
                  className="w-full px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                >
                  {Object.entries(datasets).map(([id, meta]) => (
                    <option key={id} value={id}>
                      {meta.name}
                    </option>
                  ))}
                </select>
              </label>

              <div className="grid grid-cols-3 gap-3">
                <label className="space-y-1">
                  <span className="font-medium">SFT Steps</span>
                  <input
                    type="number"
                    min={1}
                    max={50}
                    value={sftSteps}
                    onChange={(e) => setSftSteps(Number(e.target.value))}
                    className="w-full px-2.5 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium">Learning Rate</span>
                  <input
                    type="number"
                    step="0.001"
                    min={0.0001}
                    max={0.02}
                    value={sftLr}
                    onChange={(e) => setSftLr(Number(e.target.value))}
                    className="w-full px-2.5 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="font-medium">LoRA Rank</span>
                  <input
                    type="number"
                    min={2}
                    max={16}
                    disabled={!sftUseLora}
                    value={sftLoraRank}
                    onChange={(e) => setSftLoraRank(Number(e.target.value))}
                    className="w-full px-2.5 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono disabled:opacity-50"
                  />
                </label>
              </div>

              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={sftUseLora}
                  onChange={(e) => setSftUseLora(e.target.checked)}
                />
                <span>Use true LoRA low-rank attention adapters (requires a PyTorch .pt checkpoint)</span>
              </label>

              <button
                type="submit"
                disabled={runningSft || checkpoints.length === 0}
                className="w-full py-2.5 bg-blue-600 hover:bg-blue-700 text-white rounded-md font-semibold cursor-pointer disabled:opacity-50"
              >
                {runningSft ? 'Running Fine-Tuning...' : 'Run SFT / LoRA Fine-Tune'}
              </button>
            </form>
          </section>

          {/* Continuous Learning Scheduler */}
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4 text-xs">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold">Continuous Knowledge &amp; Feedback Scheduler</h2>
                <p className="text-slate-500 mt-0.5">
                  Refreshes due live web sources, tunes on user-consented corrections only, and evaluates candidate checkpoints.
                </p>
              </div>
              <button
                type="button"
                onClick={handleRunScheduledCycle}
                disabled={runningCycle}
                className="px-3 py-2 bg-slate-900 dark:bg-blue-600 text-white rounded font-semibold cursor-pointer disabled:opacity-50 shrink-0"
              >
                {runningCycle ? 'Running Cycle...' : 'Run Cycle Now'}
              </button>
            </div>

            <form onSubmit={handleCreateSchedule} className="grid grid-cols-1 sm:grid-cols-12 gap-2">
              <input
                type="text"
                value={schedName}
                onChange={(e) => setSchedName(e.target.value)}
                className="sm:col-span-6 px-3 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
                required
              />
              <select
                value={schedInterval}
                onChange={(e) => setSchedInterval(e.target.value)}
                className="sm:col-span-3 px-2.5 py-2 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950"
              >
                <option value="hourly">Hourly</option>
                <option value="daily">Daily</option>
                <option value="weekly">Weekly</option>
              </select>
              <button
                type="submit"
                className="sm:col-span-3 px-3 py-2 border border-slate-300 dark:border-slate-700 rounded font-semibold hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
              >
                Add Schedule
              </button>
            </form>

            <div className="divide-y divide-slate-100 dark:divide-slate-800 max-h-60 overflow-y-auto">
              {schedules.length === 0 ? (
                <div className="py-6 text-center text-slate-500">No schedules configured yet.</div>
              ) : (
                schedules.map((s) => (
                  <div key={s.id} className="py-2.5 flex items-center justify-between gap-3">
                    <div>
                      <div className="font-semibold">{s.name}</div>
                      <div className="font-mono text-[11px] text-slate-500">
                        {s.interval_label} · {s.tool_name}
                      </div>
                    </div>
                    <div className="font-mono text-[11px] text-slate-500">
                      {s.last_run_at ? `Last: ${s.last_run_at.slice(0, 19)}` : 'Pending first run'}
                    </div>
                  </div>
                ))
              )}
            </div>
          </section>
        </div>
      )}

      {studioTab === 'evals' && (
        <div className="space-y-6">
          {/* Model Registry & Gated Promotion */}
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
            <div className="p-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold">Model Registry &amp; Evaluation-Gated Deployment</h2>
                <p className="text-xs text-slate-500">
                  Models must pass the held-out multi-domain evaluation gate (&ge;80% score &amp; perplexity &le;2000) before production promotion.
                </p>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => handleRunEval()}
                  disabled={runningEval || !activeCheckpoint}
                  className="px-3 py-1.5 bg-blue-600 text-white rounded font-semibold cursor-pointer disabled:opacity-50"
                >
                  {runningEval ? 'Evaluating...' : 'Evaluate Active Model'}
                </button>
                <button
                  type="button"
                  onClick={handleRollback}
                  className="inline-flex items-center gap-1 px-3 py-1.5 border border-slate-300 dark:border-slate-700 rounded font-semibold hover:bg-slate-100 dark:hover:bg-slate-800 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Rollback Production
                </button>
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 dark:bg-slate-950 border-b border-slate-200 dark:border-slate-800 text-slate-500">
                  <tr>
                    <th className="py-2.5 px-3">Version</th>
                    <th className="py-2.5 px-3">Type</th>
                    <th className="py-2.5 px-3 text-right">Step</th>
                    <th className="py-2.5 px-3 text-right">Eval Score</th>
                    <th className="py-2.5 px-3">Status</th>
                    <th className="py-2.5 px-3 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {modelVersions.map((v) => (
                    <tr key={v.id}>
                      <td className="py-2.5 px-3 font-mono font-medium">{v.model_name}</td>
                      <td className="py-2.5 px-3 font-mono">{v.train_type}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">{v.step}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {v.eval_score !== null ? `${v.eval_score}%` : 'Unverified'}
                      </td>
                      <td className="py-2.5 px-3 font-mono uppercase font-semibold">
                        <span
                          className={
                            v.status === 'production'
                              ? 'text-emerald-600'
                              : v.status === 'rolled_back'
                              ? 'text-rose-600'
                              : 'text-slate-600 dark:text-slate-300'
                          }
                        >
                          {v.status}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => handleRunEval(v.checkpoint_path)}
                            disabled={runningEval}
                            className="px-2 py-1 rounded bg-slate-100 dark:bg-slate-800 hover:bg-slate-200 cursor-pointer"
                          >
                            Eval
                          </button>
                          {v.status !== 'production' && (
                            <button
                              type="button"
                              onClick={() => handlePromote(v.checkpoint_path)}
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-900 dark:bg-blue-600 text-white font-medium cursor-pointer"
                            >
                              <ArrowUpCircle className="w-3 h-3" />
                              Promote
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Evaluation Reports & Side-by-Side Comparison */}
          <section className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <GitCompare className="w-4 h-4 text-blue-600" />
                <h3 className="text-sm font-semibold">Held-Out Evaluation Reports &amp; Comparison ({evalReports.length})</h3>
              </div>

              {evalReports.length >= 2 && (
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={compareBaselineId}
                    onChange={(e) => setCompareBaselineId(e.target.value)}
                    className="px-2 py-1 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  >
                    {evalReports.map((r) => (
                      <option key={r.id} value={r.id}>
                        Baseline: {r.model_name} ({r.overall_score}%)
                      </option>
                    ))}
                  </select>
                  <select
                    value={compareCandidateId}
                    onChange={(e) => setCompareCandidateId(e.target.value)}
                    className="px-2 py-1 rounded border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-950 font-mono"
                  >
                    {evalReports.map((r) => (
                      <option key={r.id} value={r.id}>
                        Candidate: {r.model_name} ({r.overall_score}%)
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    onClick={handleCompareEvals}
                    className="px-3 py-1 bg-slate-900 dark:bg-blue-600 text-white rounded font-semibold cursor-pointer"
                  >
                    Compare
                  </button>
                </div>
              )}
            </div>

            {comparison && (
              <div className="p-3 rounded bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 font-mono flex flex-wrap items-center justify-between gap-4">
                <span>Score Delta: {comparison.score_delta_pct >= 0 ? `+${comparison.score_delta_pct}` : comparison.score_delta_pct}%</span>
                <span>Loss Delta: {comparison.loss_delta >= 0 ? `+${comparison.loss_delta}` : comparison.loss_delta}</span>
                <span className={comparison.recommend_promote ? 'text-emerald-600 font-bold' : 'text-rose-600 font-bold'}>
                  {comparison.reason}
                </span>
              </div>
            )}

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {evalReports.map((r) => (
                <div key={r.id} className="p-4 rounded border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-mono font-semibold">{r.model_name}</span>
                    <span className={`font-mono font-bold ${r.passed_gate ? 'text-emerald-600' : 'text-rose-600'}`}>
                      {r.overall_score}% · {r.passed_gate ? 'PASSED GATE' : 'FAILED GATE'}
                    </span>
                  </div>
                  <div className="font-mono text-[11px] text-slate-500">
                    eval_loss {r.eval_loss ?? '—'} · ppl {r.perplexity ?? '—'} · {r.latency_ms} ms · {r.peak_rss_mb} MB RSS
                  </div>
                  {r.metrics?.domain_scores && (
                    <div className="grid grid-cols-2 gap-1.5 pt-1 text-[11px] font-mono">
                      {Object.entries(r.metrics.domain_scores).map(([dom, sc]) => (
                        <div key={dom} className="flex justify-between px-2 py-1 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800">
                          <span className="truncate">{dom}</span>
                          <span className="font-semibold">{sc}%</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
