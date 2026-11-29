# NOVA AI — Model Training & Continuous Learning Status

**Last Updated:** 2026-11-29  
**Environment:** Linux x86_64 (`2` vCPU cores), Python 3.11.2, Node.js / Express + React + SQLite (`nova_ai/artifacts/nova.db`).  
**Hardware Honesty Note:** `torch`, `numpy`, and CUDA GPUs are not installed in this preview container; all local training runs execute genuinely via `PureNovaTransformer` (exact analytical backpropagation + AdamW on CPU up to 500k params). Models exceeding 500k params (`nova-nano-15m`, `nova-micro-125m`, `nova-small-350m`, `nova-base-1b`) are cleanly blocked with a hardware feasibility warning on CPU-only runtimes and require a PyTorch/CUDA GPU node (`NovaTransformer` + AMP/gradient checkpointing).

---

## Milestone 1: Codebase Inspection Summary

### Core Architecture & Preserved Capabilities
1. **Model Architecture (`nova_core/model/transformer_torch.py`, `pure_transformer.py`)**:
   - Decoder-only Transformer from scratch with RMSNorm, Rotary Positional Embeddings (RoPE), Grouped-Query Attention (GQA), causal masking, SwiGLU MLP, and tied embeddings.
   - `PureNovaTransformer` implements exact analytical gradients + AdamW + gradient clipping in pure Python for local CPU training & gradient verification.
2. **Tokenizer (`nova_core/tokenizer/bpe.py`)**:
   - Byte-Level BPE tokenizer supporting UTF-8 (including Telugu `తెలుగు`, Hindi, Japanese, Arabic, etc.) and special tokens (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`).
3. **Training Engine & 7-Stage Curriculum (`nova_core/train/engine.py`, `curriculum.py`)**:
   - Real cosine LR warmup/decay, gradient accumulation, validation loss evaluation, checkpoint save/load, pause/resume/stop worker control, and PyTorch/Pure-Python auto-dispatch.
   - 7-Stage progressive curriculum: `nova_basic_conversations` → `nova_general_knowledge` → `nova_math_reasoning` → `nova_advanced_math` → `nova_english_language` → `nova_english_telugu` → `nova_chatgpt_omni_curriculum`.
4. **Storage & Security (`nova_core/db/store.py`, `db/schema.sql`, `server.ts`)**:
   - Parameterized SQLite WAL persistence, `scrypt` password hashing, HMAC-SHA256 Bearer auth, SSRF-blocked web fetching, sandboxed `python3 -I` / `node` execution.
5. **Inference & Internal Reasoning (`nova_core/inference/provider.py`, `assistant.py`, `math_solver.py`, `translator.py`)**:
   - Streaming generation, pure-Python symbolic math solver (arithmetic, algebra, quadratics, 2x2 systems, calculus derivatives/integrals, matrices, combinatorics, stats, geometry), English↔Telugu translator, and hybrid curriculum + cited KB RAG synthesis.

---

## Real Observed Training, Fine-Tuning & Evaluation Results

### 1. Stage 7 Omni Curriculum (`nova-omni-curriculum`, 3L / 96d / 768 vocab)
- **Run ID:** `curriculum_nova_omni_curriculum_stage7_omni`
- **Dataset:** `nova_chatgpt_omni_curriculum`
- **Steps Completed:** `44` (`backend: pure`)
- **Train Loss:** `6.69271` → `5.96696` | **Validation Loss:** `5.65731`

### 2. LoRA Supervised Fine-Tuning (`nova-omni-curriculum-lora-sft`)
- **Run ID:** `nova_omni_stage7_lora_sft` (`train_type: lora_sft`, `lora_rank: 4`)
- **Cumulative Step:** `52` (`8` SFT steps)
- **Train Loss:** `6.48995` | **Validation Loss:** `5.99376`

### 3. Held-Out Multi-Domain Evaluation & Gated Production Promotion
| Model Version | Eval Loss | Perplexity | Overall Score | Latency (ms) | Peak RSS (MB) | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `nova-mini-curriculum` (baseline) | `5.5584` | `259.40` | `90.91%` (`10/11`) | `5421.61` | `160.05` | Passed |
| `nova-omni-curriculum-lora-sft` (production) | `5.8823` | `358.65` | `90.91%` (`10/11`) | `5999.54` | `160.05` | **Passed & Promoted** |

- **Candidate Domain Breakdown (`nova-omni-curriculum-lora-sft`):**
  - `rag_citation_and_injection_defense`: `100.0%`
  - `math`: `100.0%`
  - `advanced_math`: `100.0%`
  - `telugu_translation`: `100.0%`
  - `english`: `100.0%`
  - `instruction_memory`: `100.0%`
  - `general_qa`: `50.0%` (`1/2` held-out probes)

### 4. Automated Verification
- **Python Test Suite:** `PYTHONPATH=nova_ai/src:nova_ai python3 -m unittest discover -s nova_ai/tests -t nova_ai -v` → **29 tests passed in 15.206s (`OK`)**.

---

## Milestone Progress Tracker
- [x] **Milestone 1:** Complete codebase inspection & baseline `MODEL_TRAINING_STATUS.md`
- [x] **Milestone 2:** Dataset ingestion, provenance catalog, PII/dedup cleaning, HF/URL download & versioning (`data/registry.py`)
- [x] **Milestone 3 & 12:** Live hardware probe, feasibility warnings & checkpoint resume (`hardware/probe.py`, `train/engine.py`)
- [x] **Milestone 4:** Instruction fine-tuning (`train/finetune.py`: LoRA & full SFT) & consented-only preference feedback tuning (`feedback_entries`)
- [x] **Milestone 5:** Real-time trusted knowledge acquisition, SSRF/prompt-injection defense, publication/freshness tracking & cited RAG (`knowledge/acquisition.py`, `memory/manager.py`, `inference/assistant.py`)
- [x] **Milestone 6:** Held-out evaluation suite, comparison, gated production promotion, rollback & continuous maintenance scheduler (`eval/evaluator.py`, `ops/scheduler.py`)
- [x] **Milestone 7 & 8:** Express API routes (`/server.ts`) & Dashboard UI (`TrainingStudio.tsx`, `MemoryKnowledgePanel.tsx`, `ChatWorkspace.tsx`)
- [x] **Milestone 9:** Real curriculum + LoRA SFT + dual-model evaluation + gated promotion, 29/29 unit/integration tests, TypeScript build/lint & live endpoint verification
