# NOVA AI — Development Status & Verification Ledger

**Project**: NOVA AI (Independent General-Purpose AI Platform Built From Scratch)  
**Zero External Commercial LLM Policy**: Verified — ZERO calls to Gemini, OpenAI, Anthropic, or other commercial LLM APIs. All tokenization, Transformer neural blocks, analytical backpropagation, training, checkpointing, and autoregressive inference belong 100% to `nova_ai/`.

---

## 1. Completed Architecture & Implemented Modules

| Subsystem | Implementation Status | Primary Files |
| --- | --- | --- |
| **Configuration & Hardware Estimator** | Completed | `src/nova_core/config/schema.py`, `src/nova_core/hardware/estimator.py`, `configs/model/*.json`, `configs/train/*.json` |
| **Custom Byte-Level BPE Tokenizer** | Completed | `src/nova_core/tokenizer/bpe.py` (NFKC normalization, byte-level UTF-8 round-trip, merge training, `<\|pad\|>`/`<\|bos\|>`/`<\|eos\|>`/`<\|system\|>`/`<\|user\|>`/`<\|assistant\|>`/`<\|tool\|>`, `.json` save/load) |
| **PyTorch Decoder-Only Transformer** | Completed | `src/nova_core/model/transformer_torch.py` (`RMSNorm`, `RoPE`, GQA `CausalSelfAttention` + KV-cache, `SwiGLU` MLP, weight tying, autoregressive `generate()`) |
| **Pure-Python Neural Backend** | Completed | `src/nova_core/model/pure_transformer.py` (exact analytical backpropagation verified against finite-difference numerical gradients, `AdamW`, cosine LR, gradient clipping, `.nvckpt.json` checkpointing, streaming autoregressive inference) |
| **Training Pipeline & Engine** | Completed | `src/nova_core/train/engine.py`, `src/nova_core/data/{pipeline,starter_corpus}.py` (deterministic train/val split, batching, gradient accumulation, validation perplexity, pause/stop/resume) |
| **Model Provider Abstraction** | Completed | `src/nova_core/inference/provider.py` (`LocalPureProvider`, `LocalPyTorchProvider`, `RemoteCloudProvider`) |
| **Persistence & Auth** | Implemented with SQLite | `src/nova_core/db/store.py` (parameterized SQLite/WAL, `scrypt` per-user salted hashing, RBAC, audit logs). PostgreSQL/`pgvector` schema is deployment groundwork and is not the active runtime store. |
| **3-Tier Memory & Knowledge RAG** | Completed | `src/nova_core/memory/manager.py` (short-term context window builder, approved long-term memory with secret/token rejection, chunked TF-cosine document indexing & citation retrieval) |
| **14 Internal Tools & Restricted Execution** | Implemented with production limits | `src/nova_core/tools/registry.py` (confined per-user workspaces, `file_ops`, `project_gen`, `doc_gen`, `spreadsheet_gen`, `pdf_process`, `db_query`, `data_analyze`, `math_eval`, SSRF-protected `web_research`, `memory_tool`, `task_scheduler`, procedural `multimodal_media`). Python/JavaScript run as local subprocesses, not OS sandboxes, and are disabled in production by default. |
| **Multi-Step Task Runner** | Implemented, rule-based planner | `src/nova_core/agent/orchestrator.py` (deterministic planning, step logging, failure handling, separate `waiting_approval` gate for destructive actions). Model-generated autonomous reasoning/tool selection is not implemented yet. |
| **Backend Servers** | Implemented | `/server.ts` (Express honors `PORT`, HMAC-SHA256 Bearer tokens, rate limits, SSE chat, Python workers and due-task runner) + `src/nova_core/api/app.py` (standalone FastAPI backend) |
| **Full-Stack Web UI** | Implemented | `/src/App.tsx` + `/src/components/*` (Auth, streaming chat, Training Studio, Models & Checkpoints, local development code runner, rule-based task runner, term-based Memory & Knowledge search, research/media tools, Settings/Admin, Architecture/Hardware views, Dark/Light theme) |
| **Container & Cloud Packaging** | Implemented for CPU serving | Root `Dockerfile`, `render.yaml`, `.dockerignore`; separate `nova_ai/Dockerfile` and compose groundwork. GPU training still requires a separate GPU host. |

---

## 2. Environment & Honest Scaling Disclosure

- **Preview Sandbox Runtime**: Python `3.11.2` (stdlib `sqlite3`, `math`, `subprocess`) and Node.js `v22.23.5` are active here (`torch`, `numpy`, `fastapi`, `psycopg` are not installed in this slim container). Accordingly, live training and inference in this preview run on `PureNovaTransformer` (genuine from-scratch Transformer + analytical backpropagation + `AdamW` + `.nvckpt.json` checkpoints).
- **Model Scale Honesty**: `nova-pico-local` (~50k–130k parameters on starter corpora) validates the genuine tokenizer, Transformer architecture, gradient descent, checkpointing, and autoregressive streaming loop end-to-end. As strictly specified, it is **not** comparable to commercial frontier LLMs until scaled using the included PyTorch CUDA implementation (`NovaTransformer` 125M / 350M / 1B) and `Dockerfile.gpu` on curated multi-gigabyte corpora.

---

## 3. Acceptance Verification Checklist

- [x] **Unit & Integration Test Suite**: CI runs the Python unittest suite, including config validation, hardware estimation, tokenizer round-trips, training/checkpoint recovery, LoRA/DPO, evaluation, SSRF, dataset provenance, scheduler, per-user workspace isolation, admin bootstrap, and approval-gate regressions. See the latest GitHub Actions run for the authoritative count and result.
- [x] **End-to-End Live Web Server & API Verification** (Port 3000 Express + React frontend compilation & `tsc --noEmit` lint, 401 auth enforcement, admin register/login, background `nova-pico-local` training job with real loss reduction `6.2504 -> 5.9616`, streaming chat from trained checkpoint + clean regenerate, local development subprocess execution + per-user workspace path confinement, memory secret rejection + RAG search, agent destructive approval gate, and admin audit trail).


## 4. Production Audit Corrections (2026-11-29)

- Added redirect-by-redirect public-IP validation for web and dataset fetching, exact dataset license identifiers, and a remote record cap.
- Added per-account workspaces, scoped artifact downloads, training-job ownership checks, admin-only shared-model activation/promotion/rollback and feedback tuning, and production admin bootstrap by configured email.
- Removed the request-level agent auto-approval bypass. Destructive agent actions require a separate approval action.
- Added automatic due-source refresh and hourly/daily/weekly task execution from the Express service.
- Pinned validated DNS addresses at the actual outbound socket connection to reduce DNS-rebinding SSRF risk; added a regression test.
- Revalidate account existence and current role on each authenticated Express request.
- Use atomic SQLite scheduled-task claims to prevent duplicate runs across multiple web-service replicas.
- Enforce hardware-feasibility and available-RAM checks server-side before creating training jobs; cap production training steps and active job concurrency.
- Enforce uploader ownership for custom dataset catalog visibility, preview, overwrite, deletion, pretraining, and SFT; persist dataset provenance in run manifests and block private-corpus candidates from shared promotion.
- Confine SFT base checkpoints/tokenizers/output paths to managed model runs; direct checkpoint activation is disabled in production in favor of evaluation-gated promotion.
- Render defaults to one active training job and a 5,000-step limit; adjust only after provisioning suitable training compute.
- CI now builds the production Docker image and smoke-tests its HTTP health endpoint.
- Removed the unused Gemini SDK dependency and stale Gemini API-key configuration.
- Added a root README, Render Blueprint, combined Node/Python CPU-serving Dockerfile, and GitHub Actions checks.
- Important limits: SQLite is the active store; retrieval uses term-frequency cosine features, not learned embeddings; the planner is rule-based; image/audio artifacts are procedural; large-scale GPU training and an OS-level code-execution sandbox remain separate work.
