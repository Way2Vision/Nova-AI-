# NOVA AI

NOVA AI is an independently controlled AI application with its own tokenizer, decoder-only Transformer, training and fine-tuning pipeline, inference runtime, retrieval, and internal tools. The core chat path does not call Gemini, OpenAI, Anthropic, or another hosted commercial LLM API.

> **Honest capability note:** NOVA is an active foundation-model engineering project, not yet a ChatGPT-equivalent frontier model. The repository includes a small pure-Python CPU backend for end-to-end verification and a PyTorch backend intended for GPU-scale training. Model quality depends on licensed data, compute, training time, and held-out evaluation.

## Repository layout

- `src/` — React + TypeScript web application.
- `server.ts` — Express API, authentication, SSE chat streaming, and Python worker bridge.
- `nova_ai/src/nova_core/tokenizer/` — custom byte-level BPE tokenizer.
- `nova_ai/src/nova_core/model/` — from-scratch decoder-only Transformer implementations.
- `nova_ai/src/nova_core/train/` — pretraining, SFT, LoRA, and DPO.
- `nova_ai/src/nova_core/inference/` — local providers and assistant routing.
- `nova_ai/src/nova_core/knowledge/` and `memory/` — web ingestion, retrieval, and citations.
- `nova_ai/src/nova_core/tools/` and `agent/` — internal tools and approval-gated task execution.
- `nova_ai/tests/` — Python unit and integration tests.

## Local development

Requirements: Node.js 22+, Python 3.11+, and a supported PyTorch build for GPU training.

1. Install the web dependencies:

   ```bash
   npm install
   ```

2. Set up the Python runtime:

   ```bash
   cd nova_ai
   python -m venv .venv
   # Windows PowerShell: .venv\\Scripts\\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   pip install -e .
   cd ..
   ```

3. Configure the root environment:

   ```bash
   cp .env.example .env
   ```

   For production, set `NODE_ENV=production` and generate a unique `NOVA_SESSION_SECRET` with `openssl rand -hex 32`. Never commit real secrets.

4. Start the app:

   ```bash
   npm run dev
   ```

   The Express API defaults to port 3000 and honors the hosting platform's `PORT` environment variable.

- **Operational safeguards:** authenticated requests re-check current account/role state; scheduled jobs use atomic SQLite claims so multiple web replicas do not execute the same due task concurrently.
- **Training boundary:** model training, dataset ingestion, evaluation, model promotion and rollback are administrator-only. End users can chat with the published model and manage their own private memories/documents; those personal records do not silently modify shared model weights.
- **Outbound network safety:** web and dataset fetches validate each redirect and pin DNS-resolved public IPs at connection time to reduce SSRF and DNS-rebinding risk.
- **Reverse-proxy awareness:** Render is configured as one trusted proxy hop so IP-based login/registration rate limits use the client IP rather than the shared proxy address.

## Deploy to Render

The repository includes a Render Blueprint (`render.yaml`) and a combined Node/Python `Dockerfile`.

1. Connect this GitHub repository to Render and create the Blueprint.
2. Set `NOVA_BOOTSTRAP_ADMIN_EMAIL` to the email address that should own the first production administrator account.
3. Render generates `NOVA_SESSION_SECRET`; keep it private and do not rotate it without planning to invalidate active sessions.
4. The Blueprint mounts a persistent disk at `nova_ai/artifacts` for SQLite, user workspaces, and model checkpoints.
5. The web service installs CPU-only PyTorch. Use a separate GPU-capable training machine for meaningful pretraining or larger fine-tuning runs; do not expect the Render web instance to train large models.
6. Render defaults to one active training job and a 5,000-step cap to protect the serving instance. Raise `NOVA_MAX_ACTIVE_TRAINING_JOBS` and `NOVA_MAX_TRAINING_STEPS` only after provisioning appropriate compute and monitoring memory.

The Docker image runs the Express/React application and its Python service in one container. The Render instance is a serving/control-plane deployment, not a GPU training cluster.

## Published model lifecycle

NOVA separates model development from end-user inference:

1. Administrators ingest approved/licensed training datasets and train candidate checkpoints in Training Studio.
2. Candidate checkpoints remain private to the training workflow and are not served to end users.
3. Administrators run held-out evaluation. Promotion is rejected unless the candidate passes the evaluation gate and dataset provenance checks.
4. Promotion copies the evaluated checkpoint and tokenizer into a new immutable release under `artifacts/runs/`. The production pointer is switched only after the snapshot is complete.
5. Every end-user chat request and the standalone completion API load the registered production release. A conversation cannot pin an unapproved candidate checkpoint.
6. New training runs create new candidates while users continue chatting with the existing release. Publishing a newer release changes the production pointer; rollback selects a previously published release.

Training Studio, dataset ingestion, evaluation, promotion, and rollback are administrator-only. Regular users see the published model and use their own private memory/document retrieval as optional context; personal uploads do not train or change the shared model.

## Train NOVA

1. Sign in as an administrator. In local development, the first registered account becomes the initial administrator. In production, set `NOVA_BOOTSTRAP_ADMIN_EMAIL`; only that email can claim the initial administrator role, even if another visitor registers first.
2. Open **Training Studio** and run the hardware feasibility check.
3. Start with a small CPU-compatible configuration to verify the tokenizer, data pipeline, optimizer, checkpointing, and inference loop.
4. Use a CUDA-capable PyTorch environment for larger configurations. Do not attempt 125M/350M/1B training on a small CPU instance.
5. Use datasets only when you have confirmed their actual terms permit model training. The license field is a provenance declaration, not an automated legal verification.
6. Run held-out evaluation before promoting a candidate. Promotion and rollback are administrator-only operations.

## What is implemented vs. infrastructure-dependent

Implemented in code: custom tokenizer and Transformer, CPU training path, PyTorch training path, instruction SFT, LoRA and DPO paths, checkpointing, evaluation reports, gated promotion, local retrieval, URL knowledge ingestion, citation metadata, tool execution, and chat UI.

Requires real deployment resources or additional model weights: frontier-scale pretraining, large curated licensed corpora, GPU clusters, production-grade distributed training, learned embedding retrieval/vector database integration, and high-quality image/audio/video generation or understanding. The agent's task planner is currently rule-based rather than a model-generated reasoning planner. The current procedural image/audio tools create simple local artifacts; they are not substitutes for trained diffusion, speech, or vision models.

Arbitrary Python/JavaScript subprocess execution is disabled in production by default because `python -I` and Node subprocesses are not OS-level sandboxes. Do not enable `NOVA_ALLOW_UNSANDBOXED_CODE_EXECUTION` on a public server; integrate a dedicated container/VM sandbox first.

The default knowledge retrieval remains normalized term-frequency cosine search. An opt-in RAG 2.0 branch adds persistent multilingual sentence embeddings, hybrid keyword/semantic ranking, optional cross-encoder reranking, and held-out retrieval evaluation while preserving the lexical fallback. See [RAG 2.0 setup and rollout](nova_ai/RAG2.md). Live web lookup is used for current or locally-unmatched factual questions, and background refresh applies only to URLs a user has explicitly added.

The primary application persistence layer currently uses SQLite with WAL. PostgreSQL/pgvector schema and container configuration are included as deployment groundwork; do not assume the runtime is using pgvector until a PostgreSQL store adapter is integrated and selected.

## Verification

From the repository root:

```bash
npm run lint
npm run build
cd nova_ai
PYTHONPATH=src python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs the web build/type-check and Python test suite on pushes and pull requests.


## Google Colab GPU training

For the first external-GPU instruction-tuning workflow, use the [Colab QLoRA guide](nova_ai/colab/README.md) and open [`NOVA_Colab_QLoRA.ipynb`](nova_ai/colab/NOVA_Colab_QLoRA.ipynb) in Google Colab. The starter uses Qwen2.5-1.5B-Instruct with 4-bit QLoRA and stores a candidate adapter plus a provenance/evaluation manifest. It does not publish to production. The current NOVA production inference loader expects NOVA-native immutable releases; Hugging Face PEFT adapter serving and the gated import/publish bridge are a subsequent integration task. Never manually point `production_checkpoint` at an adapter directory.
