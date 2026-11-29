export type AppPage =
  | 'chat'
  | 'training'
  | 'models'
  | 'coding'
  | 'agent'
  | 'memory'
  | 'research'
  | 'settings'
  | 'architecture';

export type ActiveSection =
  | 'architecture'
  | 'neural'
  | 'hardware'
  | 'repo'
  | 'roadmap';

export interface AuthUser {
  id: string;
  email: string;
  display_name: string;
  role: 'admin' | 'user';
  preferences: Record<string, unknown>;
  created_at: string;
}

export interface Conversation {
  id: string;
  user_id: string;
  title: string;
  system_prompt: string;
  model_checkpoint: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  conversation_id: string;
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  attachments: { name: string; content: string }[];
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface TrainingMetric {
  step: number;
  train_loss: number;
  val_loss: number | null;
  lr: number;
  grad_norm: number;
  tokens_per_sec: number;
  created_at?: string;
}

export interface TrainingJob {
  id: string;
  user_id: string;
  run_name: string;
  model_name: string;
  dataset_id: string;
  status: 'pending' | 'running' | 'paused' | 'completed' | 'failed' | 'stopped';
  backend: string;
  config: { model: ModelConfig; train: TrainConfig };
  checkpoint_path: string;
  tokenizer_path: string;
  current_step: number;
  max_steps: number;
  latest_loss: number | null;
  latest_val_loss: number | null;
  error_message: string;
  created_at: string;
  updated_at: string;
  metrics?: TrainingMetric[];
}

export interface CheckpointInfo {
  path: string;
  tokenizer_path: string;
  job_id: string;
  model_name: string;
  step: number;
  latest_loss: number | null;
  size_kb: number;
}

export interface ToolSpec {
  name: string;
  category: string;
  description: string;
  permission_tier: string;
  requires_approval: boolean;
}

export interface AgentTask {
  id: string;
  user_id: string;
  goal: string;
  status: 'pending' | 'planning' | 'running' | 'waiting_approval' | 'completed' | 'failed' | 'cancelled';
  plan: { id: number; title: string; tool: string; args: Record<string, unknown>; destructive: boolean }[];
  steps: { step_id: number; title: string; tool: string; status: string; output: unknown }[];
  pending_approval: { step_id: number; title: string; tool: string; args: Record<string, unknown>; reason: string } | null;
  final_result: string;
  created_at: string;
  updated_at: string;
}

export interface MemoryRecord {
  id: string;
  user_id: string;
  scope: 'long_term' | 'project' | 'session';
  content: string;
  tags: string[];
  approved: boolean;
  created_at: string;
  score?: number;
}

export interface KnowledgeDoc {
  document_name: string;
  chunk_count: number;
  preview: string;
  created_at: string;
  url?: string;
  domain?: string;
  reliability?: string;
  published_at?: string;
  fetched_at?: string;
}

export interface HardwareProbe {
  cpu_cores: number;
  ram_total_gb: number;
  ram_avail_gb: number;
  disk_free_gb: number;
  torch_installed: boolean;
  cuda_available: boolean;
  mps_available: boolean;
  gpu_name: string;
  gpu_vram_total_gb: number;
  gpu_vram_used_gb: number;
  gpu_utilization_pct: number;
  hardware_tier: string;
  recommended_models: string[];
  active_backend: string;
}

export interface FeasibilityResult {
  feasible: boolean;
  total_params: number;
  estimated_vram_gib: number;
  recommended_gpu_tier: string;
  warnings: string[];
  recommended_override: Record<string, unknown> | null;
  hardware: HardwareProbe;
}

export interface DatasetCatalogEntry {
  id: string;
  name: string;
  source: string;
  download_url: string;
  license: string;
  collection_date: string;
  language: string;
  size_bytes: number;
  record_count: number;
  dedup_count: number;
  pii_redacted_count: number;
  split_counts: { train?: number; val?: number; test?: number };
  processing_status: string;
  training_eligible: boolean;
  version: string;
  file_path: string;
  created_by?: string | null;
  created_at: string;
}

export interface EvalReport {
  id: string;
  user_id?: string | null;
  model_name: string;
  checkpoint_path: string;
  eval_loss: number | null;
  perplexity: number | null;
  overall_score: number;
  assistant_overall_score?: number;
  latency_ms: number;
  peak_rss_mb: number;
  metrics: {
    domain_scores?: Record<string, number>;
    model_overall_score?: number;
    model_probe_details?: Array<Record<string, unknown>>;
    assistant_overall_score?: number;
    assistant_domain_scores?: Record<string, number>;
    assistant_probe_details?: Array<Record<string, unknown>>;
    probes_passed?: number;
    probes_total?: number;
    probe_details?: Array<Record<string, unknown>>;
    trained_steps?: number;
  };
  passed_gate: boolean;
  created_at: string;
}

export interface ModelVersion {
  id: string;
  model_name: string;
  checkpoint_path: string;
  tokenizer_path: string;
  train_type: string;
  step: number;
  train_loss: number | null;
  eval_score: number | null;
  eval_report_id: string;
  status: 'candidate' | 'production' | 'archived' | 'rolled_back';
  created_at: string;
  promoted_at: string;
}

export interface ScheduledTask {
  id: string;
  user_id: string;
  name: string;
  interval_label: string;
  tool_name: string;
  tool_args: Record<string, unknown>;
  enabled: boolean;
  last_run_at: string | null;
  created_at: string;
}

export interface FeedbackEntry {
  id: string;
  user_id: string;
  conversation_id: string;
  message_id: string;
  prompt_text: string;
  response_text: string;
  rating: 'helpful' | 'not_helpful' | 'correction';
  corrected_answer: string;
  consent_for_training: boolean;
  status: string;
  created_at: string;
}

export interface SystemSettings {
  deployment_mode: 'local' | 'private_cloud';
  active_checkpoint: string;
  active_tokenizer: string;
  production_checkpoint?: string;
  remote_inference_url: string;
  sandbox_timeout_sec: number;
  allow_web_research: boolean;
}

export interface ModelConfig {
  model_name: string;
  vocab_size: number;
  max_seq_len: number;
  n_layers: number;
  d_model: number;
  n_heads: number;
  n_kv_heads: number;
  d_ff: number;
  norm_type: 'rmsnorm' | 'layernorm';
  norm_eps: number;
  pos_encoding: 'rope' | 'learned';
  rope_theta: number;
  activation: 'swiglu' | 'gelu';
  bias: boolean;
  tie_word_embeddings: boolean;
  dropout: number;
  init_std: number;
  precision: 'fp32' | 'fp16' | 'bf16';
}

export interface TrainConfig {
  run_name: string;
  seed: number;
  device: 'auto' | 'cpu' | 'cuda' | 'mps';
  micro_batch_size: number;
  grad_accum_steps: number;
  seq_len: number;
  max_steps: number;
  learning_rate: number;
  min_learning_rate: number;
  weight_decay: number;
  beta1: number;
  beta2: number;
  grad_clip: number;
  warmup_steps: number;
  activation_checkpointing: boolean;
  mixed_precision: 'fp32' | 'fp16' | 'bf16';
  checkpoint_interval: number;
  eval_interval: number;
}

export interface ParameterBreakdown {
  token_embeddings: number;
  positional_embeddings: number;
  attention_per_layer: number;
  ffn_per_layer: number;
  norms_per_layer: number;
  all_layers: number;
  final_norm: number;
  lm_head: number;
  total_params: number;
  non_embedding_params: number;
}

export interface HardwareEstimate {
  model_name: string;
  total_params: number;
  non_embedding_params: number;
  weights_gib: number;
  gradients_gib: number;
  optimizer_states_gib: number;
  activations_gib: number;
  cuda_overhead_gib: number;
  total_training_vram_gib: number;
  kv_cache_per_seq_mib: number;
  inference_weights_gib: number;
  flops_per_step: number;
  tokens_per_step: number;
  chinchilla_optimal_tokens: number;
  recommended_gpu_tier: string;
}

export interface PresetBundle {
  model: ModelConfig;
  train: TrainConfig;
  breakdown: ParameterBreakdown;
  estimate: HardwareEstimate;
}

export interface VerifyCheck {
  name: string;
  passed: boolean;
  detail: string;
}

export interface SystemReport {
  python_version: string;
  platform_system: string;
  platform_machine: string;
  cpu_cores: number;
  ram_total_gib: number | null;
  torch_installed: boolean;
  torch_version: string | null;
  cuda_available: boolean;
  cuda_device_count: number;
  cuda_devices: string[];
  mps_available: boolean;
  recommended_device: string;
}

export interface Phase1VerificationResult {
  verifyExitCode: number;
  verifyDurationMs: number;
  verifyData: {
    phase: number;
    passed: boolean;
    system: SystemReport;
    checks: VerifyCheck[];
    presets: HardwareEstimate[];
  } | null;
  verifyRawError: string;
  testExitCode: number;
  testDurationMs: number;
  testOutput: string;
}

export interface RepoFileEntry {
  path: string;
  name: string;
  directory: string;
  sizeBytes: number;
}

export interface RepoFilePayload {
  path: string;
  lines: number;
  bytes: number;
  content: string;
}
