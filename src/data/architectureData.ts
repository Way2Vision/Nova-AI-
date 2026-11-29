export interface ArchitectureLayer {
  id: string;
  index: string;
  title: string;
  subtitle: string;
  ownership: string;
  components: string[];
  designRationale: string;
}

export interface NeuralComponentSpec {
  id: string;
  name: string;
  equation: string;
  tensorFlow: string;
  beginnerExplanation: string;
  engineeringChoice: string;
}

export interface RoadmapPhase {
  phase: number;
  title: string;
  status: 'completed' | 'next' | 'planned';
  summary: string;
  deliverables: string[];
  verificationGate: string;
}

export const ARCHITECTURE_LAYERS: ArchitectureLayer[] = [
  {
    id: 'core-model',
    index: '01',
    title: 'Core Neural Model & Custom Tokenizer',
    subtitle: 'Independent PyTorch Decoder-Only Transformer + Byte-Level BPE',
    ownership: '100% First-Principles PyTorch · Zero Commercial LLM APIs',
    components: [
      'Byte-level BPE tokenizer with NFKC normalization, special control tokens, and lossless UTF-8 fallback',
      'Pre-Norm Transformer stack using RMSNorm and Rotary Positional Embeddings (RoPE)',
      'Grouped-Query Causal Self-Attention (GQA) for compact KV-cache memory during inference',
      'SwiGLU gated feed-forward layers and tied token embedding / LM head weights',
    ],
    designRationale:
      'Every matrix multiplication, causal mask, rotary rotation, and cross-entropy loss calculation is written directly in PyTorch so NOVA AI owns its weights, architecture, and scaling behavior without external vendor lock-in.',
  },
  {
    id: 'training-engine',
    index: '02',
    title: 'Data Curation & Pretraining Engine',
    subtitle: 'Provenance-Tracked Sharded Datasets + Mixed-Precision Optimizer',
    ownership: 'Deterministic Seeding · Checkpointing · Loss & Validation Telemetry',
    components: [
      'License-aware ingestion pipeline with MinHash deduplication, perplexity filtering, and language tagging',
      'Binary uint16/uint32 memory-mapped dataset shards for zero-copy streaming across CPU and GPU',
      'AdamW optimizer with decoupled weight decay, cosine learning rate warmup/decay, and gradient accumulation',
      'Interrupt-safe atomic checkpoints saving model weights, optimizer state, RNG state, and data cursor',
    ],
    designRationale:
      'Separating raw data provenance and binary shard generation from the training loop prevents training stalls, respects copyright/licensing boundaries, and enables exact run resumption after hardware interruptions.',
  },
  {
    id: 'inference-provider',
    index: '03',
    title: 'Unified Inference Engine & Model Provider Interface',
    subtitle: 'Local CPU/GPU Runtime and Private Cloud GPU Serving Under One Contract',
    ownership: 'Offline Local Mode · Private Cloud Mode · KV-Cache Decoding',
    components: [
      'Common ModelProvider interface decoupling application logic from local vs. remote execution',
      'Incremental KV-cache autoregressive decoder with temperature, top-k, top-p, and repetition controls',
      'Quantized weight loading path (fp16, bf16, int8) for consumer hardware deployment',
      'Streaming token generator via Server-Sent Events (SSE) for responsive interactive UIs',
    ],
    designRationale:
      'A strict provider abstraction lets the same backend and web workspace switch seamlessly from an offline laptop checkpoint to a dedicated private-cloud A100/H100 inference node without rewriting any application code.',
  },
  {
    id: 'agent-runtime',
    index: '04',
    title: 'Internal AI Agent & Tool Orchestration Engine',
    subtitle: 'Plan -> Authorize -> Execute -> Inspect -> Verify Loop',
    ownership: 'Built-in Tool Registry · No Mandatory External MCP Servers',
    components: [
      'Task planner decomposing complex user goals into typed, inspectable execution steps',
      'Internal tool registry: File Manager, Sandboxed Python/JS Runtimes, Symbolic Math, Search, Data Analyzer',
      'Output inspector with automatic retry, trace debugging, and error-recovery rules',
      'Explicit human-in-the-loop approval gates before any destructive filesystem or state change',
    ],
    designRationale:
      'Language generation alone hallucinates arithmetic and lacks real-world grounding. Binding the model to internal deterministic tools (like Python execution and symbolic math) turns NOVA AI into an operational engineering system.',
  },
  {
    id: 'memory-system',
    index: '05',
    title: 'Three-Tier Memory & Knowledge Retrieval',
    subtitle: 'PostgreSQL + pgvector Semantic Search with Explicit User Controls',
    ownership: 'Short-Term Context · Long-Term Preferences · Document Knowledge Base',
    components: [
      'Short-term sliding context window and active task scratchpad per session',
      'Long-term user-approved memory stored in PostgreSQL with retention policies and instant deletion',
      'Knowledge memory indexing uploaded codebases, PDFs, and docs via hybrid BM25 + pgvector embeddings',
      'Strict PII redaction filter preventing indiscriminate storage of secrets or private credentials',
    ],
    designRationale:
      'Using PostgreSQL with pgvector unifies transactional user/session data and vector similarity search in one battle-tested database, avoiding operational sprawl while preserving full user control over stored memories.',
  },
  {
    id: 'security-sandbox',
    index: '06',
    title: 'Sandboxed Dev Environment, Security & Web Platform',
    subtitle: 'FastAPI Backend · React Workspace · Container Isolation & Audit Logs',
    ownership: 'Zero Host Execution · Rate Limits · RBAC · Auditability',
    components: [
      'Ephemeral Docker / cgroup sandboxes with strict CPU, RAM, disk, timeout, and egress network limits',
      'Prompt-injection boundary tagging untrusted retrieved documents separately from system instructions',
      'FastAPI gateway with JWT/session authentication, per-user rate limiting, and immutable audit trails',
      'Responsive React workspace supporting multi-session chat, code diffs, tool traces, and admin telemetry',
    ],
    designRationale:
      'Generated code is untrusted by definition. Security is designed into Phase 1 and enforced at the container boundary so neither accidental bugs nor adversarial prompt injections can touch the host OS.',
  },
];

export const NEURAL_COMPONENTS: NeuralComponentSpec[] = [
  {
    id: 'embeddings',
    name: 'Token Embeddings & Weight Tying',
    equation: 'X_0 = E[token_ids],   logits = X_final @ E^T',
    tensorFlow: '(B, T) int64  ->  (B, T, d_model) float',
    beginnerExplanation:
      'Every subword token ID (an integer between 0 and vocab_size - 1) looks up a learnable vector of length d_model. By sharing (tying) this exact matrix with the final vocabulary projection on smaller models, we save millions of parameters and improve generalization.',
    engineeringChoice:
      'Enabled by default for <= 350M models (saves 6.3M–33.5M parameters); untied for >= 1B models where output specialization improves perplexity.',
  },
  {
    id: 'rmsnorm',
    name: 'Pre-Norm RMSNorm',
    equation: 'RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma',
    tensorFlow: '(B, T, d_model)  ->  (B, T, d_model)',
    beginnerExplanation:
      'Instead of subtracting the mean and dividing by standard deviation (LayerNorm), RMSNorm rescales vectors using only their root-mean-square magnitude. Applying it BEFORE attention and FFN blocks keeps gradients well-behaved across deep stacks.',
    engineeringChoice:
      'Pre-Norm eliminates the need for fragile learning-rate warmup hacks on small models, and RMSNorm cuts normalization compute by ~15-30% compared to LayerNorm with identical validation loss.',
  },
  {
    id: 'rope',
    name: 'Rotary Positional Embeddings (RoPE)',
    equation: 'R(theta, m) * q_m,   where <R(m)q, R(n)k> depends only on (m - n)',
    tensorFlow: '(B, n_heads, T, head_dim) rotated per position m in [0..T-1]',
    beginnerExplanation:
      'Transformers process all tokens in parallel, so they need a way to know word order. RoPE rotates each pair of query/key dimensions by an angle proportional to token position. The dot product between token m and token n naturally depends on their relative distance (m - n).',
    engineeringChoice:
      'Replaces learned absolute position tables, requires zero trainable parameters, and supports context-length extension via theta base scaling.',
  },
  {
    id: 'gqa',
    name: 'Grouped-Query Causal Self-Attention (GQA)',
    equation: 'Attn(Q, K, V) = softmax((Q @ K^T) / sqrt(d_h) + M_causal) @ V',
    tensorFlow: 'Q: (B, H, T, d_h),  K/V: (B, H_kv, T, d_h) repeated H/H_kv times',
    beginnerExplanation:
      'Each token asks questions (Queries) to previous tokens (Keys) and blends their information (Values). The causal mask M_causal sets future positions to -infinity so token t can never peek at token t+1. With GQA, multiple Query heads share fewer Key/Value heads.',
    engineeringChoice:
      'Sharing K/V heads (e.g., 6 Q heads : 2 KV heads on Nano, 14:2 on 1B) shrinks inference KV-cache memory by 3x–7x with virtually zero loss in reasoning quality.',
  },
  {
    id: 'swiglu',
    name: 'SwiGLU Gated Feed-Forward Network',
    equation: 'SwiGLU(x) = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down',
    tensorFlow: '(B, T, d_model) -> (B, T, d_ff) -> (B, T, d_model)',
    beginnerExplanation:
      'After attention gathers context across tokens, the feed-forward block processes each token independently as a key-value knowledge store. SwiGLU uses a smooth SiLU gate to selectively amplify useful features before projecting back to d_model.',
    engineeringChoice:
      'Using 3 matrices with d_ff approx (8/3)*d_model rounded to a multiple of 256 keeps parameter count equal to a standard 4*d_model GELU FFN while consistently achieving lower cross-entropy loss.',
  },
  {
    id: 'loss',
    name: 'Autoregressive Next-Token Cross-Entropy',
    equation: 'L = - (1 / (B * T)) * sum log P(x_{t+1} | x_1 .. x_t)',
    tensorFlow: 'logits (B, T, V) vs targets (B, T) -> scalar loss',
    beginnerExplanation:
      'At every position t, the model outputs a probability score across the entire vocabulary for what token comes at t+1. Cross-entropy penalizes the model whenever it assigns low probability to the true next token.',
    engineeringChoice:
      'Logits are always cast to fp32 before softmax/cross-entropy even during bf16 mixed-precision training to prevent numerical underflow.',
  },
];

export const ROADMAP_PHASES: RoadmapPhase[] = [
  {
    phase: 1,
    title: 'Development Environment & Repository Foundation',
    status: 'completed',
    summary: 'Repository layout, typed config validation, hardware/VRAM analytical estimator, deterministic seeding, JSONL logger, diagnostics CLI, and automated unit tests.',
    deliverables: ['nova_ai/ repository scaffold', 'ModelConfig & TrainConfig validators', 'Analytical VRAM/FLOPs estimator', '11 passing unit tests + CLI'],
    verificationGate: 'python3 -m nova_core.cli verify && python3 -m unittest discover -s tests -v passes 100%',
  },
  {
    phase: 2,
    title: 'Independent Byte-Level BPE Tokenizer',
    status: 'next',
    summary: 'Implement NFKC normalization, regex pre-tokenization, pair-frequency BPE merge trainer from scratch, special tokens, encode/decode, and binary vocab serialization.',
    deliverables: ['nova_core.tokenizer.bpe', 'vocab trainer & serializer', 'lossless round-trip UTF-8 tests'],
    verificationGate: '100% lossless encode(decode(text)) across English, code, math symbols, and multilingual UTF-8.',
  },
  {
    phase: 3,
    title: 'Transformer Architecture Implementation (PyTorch)',
    status: 'planned',
    summary: 'Implement RMSNorm, RoPE cache, Causal GQA Attention, SwiGLU MLP, Residual Blocks, and weight initialization from scratch in PyTorch.',
    deliverables: ['nova_core.model.norms', 'nova_core.model.rope', 'nova_core.model.attention', 'nova_core.model.transformer'],
    verificationGate: 'Exact causal invariance test (changing token t+1 never alters logits at position <= t) and parameter count match vs. Phase 1 estimator.',
  },
  {
    phase: 4,
    title: 'Forward Pass, Loss & Autoregressive Generation',
    status: 'planned',
    summary: 'Implement KV-cached forward pass, fp32 cross-entropy loss, temperature/top-k/top-p sampling, and checkpoint save/load round-trips.',
    deliverables: ['KV-cache decoding engine', 'greedy & nucleus sampling', 'safetensors/pt checkpoint serializer'],
    verificationGate: 'Cached token-by-token generation matches full uncached forward pass within 1e-5 tolerance.',
  },
  {
    phase: 5,
    title: 'Training Dataset Pipeline & Sharding',
    status: 'planned',
    summary: 'Build provenance-aware data cleaner, MinHash deduplicator, quality filter, and uint16/uint32 mmap shard writer.',
    deliverables: ['Dataset manifest with license metadata', 'Streaming shard writer & DataLoader', 'Train/Val zero-overlap split'],
    verificationGate: 'Zero train/validation document leakage and deterministic batch ordering across restarts.',
  },
  {
    phase: 6,
    title: 'Training Engine & Mixed-Precision Loop',
    status: 'planned',
    summary: 'Implement AdamW optimizer, cosine LR scheduler, gradient accumulation, gradient clipping, bf16 autocast, and atomic checkpoint recovery.',
    deliverables: ['nova_core.train.trainer', 'Cosine warmup scheduler', 'Crash-resume verification test'],
    verificationGate: 'Resuming from checkpoint at step N reproduces identical step N+1 loss and gradients.',
  },
  {
    phase: 7,
    title: 'Initial Base Model Pretraining (Nano -> Micro)',
    status: 'planned',
    summary: 'Train nova-nano-15m locally to verify convergence, then scale to nova-micro-125m on curated open-license text, code, and math corpora.',
    deliverables: ['Trained nova-nano-15m checkpoint', 'Loss/perplexity training curves', 'Empirical scaling report'],
    verificationGate: 'Smooth validation loss decrease matching scaling expectations and coherent text/code completion.',
  },
  {
    phase: 8,
    title: 'Evaluation Harness & Inference Optimization',
    status: 'planned',
    summary: 'Build reproducible benchmark runner measuring perplexity, HumanEval-style coding tests, arithmetic accuracy, and tokens/sec throughput.',
    deliverables: ['Reproducible eval suite', 'KV-cache throughput profiler', 'Versioned benchmark ledger'],
    verificationGate: 'Automated eval report with zero fabricated scores and reproducible seed logs.',
  },
  {
    phase: 9,
    title: 'Conversational Instruction Tuning (SFT)',
    status: 'planned',
    summary: 'Apply chat template special tokens and masked assistant-only loss to tune the base model for instruction following and multi-turn dialogue.',
    deliverables: ['Chat format specification', 'Loss-masked SFT dataset loader', 'Safety & refusal boundary tests'],
    verificationGate: 'Instruction-following accuracy improvement over base checkpoint without catastrophic forgetting.',
  },
  {
    phase: 10,
    title: 'FastAPI Backend & React AI Workspace',
    status: 'planned',
    summary: 'Connect NOVA inference engine to FastAPI SSE streaming endpoints and a responsive multi-session chat & project UI.',
    deliverables: ['FastAPI inference gateway', 'Multi-session React chat UI', 'Model & sampling controls'],
    verificationGate: 'End-to-end streaming inference from local checkpoint to browser UI with auth and rate limits.',
  },
  {
    phase: 11,
    title: 'Internal AI Agent & Tool Registry',
    status: 'planned',
    summary: 'Implement structured tool calling, planner/verifier loop, and built-in File, Code, Math, Search, and Data tools.',
    deliverables: ['Internal tool registry & permission policy', 'Multi-step agent loop', 'Tool trace inspector UI'],
    verificationGate: 'Agent solves multi-step math + code verification tasks deterministically using internal tools.',
  },
  {
    phase: 12,
    title: 'Three-Tier Memory (PostgreSQL + pgvector)',
    status: 'planned',
    summary: 'Implement short-term context, user-approved long-term memory, and uploaded document knowledge indexing with deletion controls.',
    deliverables: ['Postgres + pgvector schema', 'Hybrid retrieval pipeline', 'Memory management & wipe UI'],
    verificationGate: 'Accurate document citation retrieval and verified hard-deletion of user memories.',
  },
  {
    phase: 13,
    title: 'Sandboxed Software Development Environment',
    status: 'planned',
    summary: 'Provide isolated Docker container execution with CPU/RAM/network limits, audit logging, and human approval for destructive edits.',
    deliverables: ['Containerized Python/JS runner', 'Resource/timeout enforcer', 'Approval workflow & audit log'],
    verificationGate: 'Host filesystem and network remain unreachable from untrusted generated code inside sandbox.',
  },
  {
    phase: 14,
    title: 'Modular Multimodal Subsystems',
    status: 'planned',
    summary: 'Integrate dedicated vision encoder, image generation adapter, and audio ASR/TTS pipelines behind explicit capability flags.',
    deliverables: ['Document/image understanding adapter', 'Audio transcription pipeline', 'Capability registry checks'],
    verificationGate: 'Each modality reports true readiness status and passes dedicated integration tests.',
  },
  {
    phase: 15,
    title: 'Local & Private Cloud Provider Deployment',
    status: 'planned',
    summary: 'Ship Docker Compose for offline local stations and GPU inference worker manifests for private cloud deployments.',
    deliverables: ['Local offline bundle', 'Private cloud GPU worker', 'Provider parity test suite'],
    verificationGate: 'Zero code changes required to switch UI/API between local checkpoint and remote GPU node.',
  },
  {
    phase: 16,
    title: 'Security Hardening & Production Release',
    status: 'planned',
    summary: 'Conduct prompt-injection red teaming, secret scanning, backup/restore drills, and automated CI/CD verification.',
    deliverables: ['Security audit report', 'Automated backup & recovery', 'Production release checklist'],
    verificationGate: 'All security, load, and regression suites pass cleanly.',
  },
];

export const REPO_TREE_DESIGN_NOTES = [
  { path: 'nova_ai/configs/', purpose: 'Versioned JSON/YAML model architectures and training schedules' },
  { path: 'nova_ai/src/nova_core/config/', purpose: 'Typed dataclass schemas and mathematical invariant validators' },
  { path: 'nova_ai/src/nova_core/hardware/', purpose: 'Analytical parameter, AdamW VRAM, KV-cache, and FLOPs estimator' },
  { path: 'nova_ai/src/nova_core/runtime/', purpose: 'Deterministic RNG seeding, JSONL logging, and hardware diagnostics' },
  { path: 'nova_ai/tests/', purpose: 'Automated unit tests verifying configs, math formulas, and runtime' },
];
