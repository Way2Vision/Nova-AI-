# NOVA AI — Independent General-Purpose AI Platform

NOVA AI is an independently engineered, general-purpose AI ecosystem built from first principles: custom BPE tokenizer, decoder-only Transformer implemented from scratch in PyTorch, custom training and inference engines, PostgreSQL + pgvector memory system, internal tool-calling agent runtime, and local/private-cloud deployment.

## Phase 1 Status: Repository, Configuration, Diagnostics & Hardware Estimator

Phase 1 establishes the deterministic engineering foundation required before writing neural-network tensors:
- Typed configuration schemas (`nova_core.config.schema`) with strict invariant validation (e.g., GQA head divisibility, context bounds, AdamW beta checks).
- Exact analytical parameter, VRAM, KV-cache, and FLOPs estimator (`nova_core.hardware.estimator`).
- Reproducible RNG seeding (`nova_core.runtime.seeding`), structured JSONL logging (`nova_core.runtime.logging`), and environment/accelerator probing (`nova_core.runtime.diagnostics`).
- CLI verification harness (`nova_core.cli`) and automated unit tests (`tests/`).

## Quick Start

```bash
cd nova_ai
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"

# Verify Phase 1
PYTHONPATH=src python3 -m nova_core.cli verify
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Hugging Face / PEFT inference (candidate integration)

The application includes an optional Hugging Face PEFT inference provider. Install it with:

```bash
pip install -e ".[platform,hf-inference]"
```

PEFT adapters are not native NOVA `.nvckpt.json` or `.pt` checkpoints. Do not point a native checkpoint at an adapter directory. An administrator can register a candidate after copying its `adapter/`, `tokenizer/`, and `candidate_manifest.json` into a new directory under `artifacts/runs/`, then invoking the `register_peft_candidate` service RPC with that directory.

Registration validates the artifact type, unpublished status, required files, and path confinement. It does not publish the candidate. The current native evaluation and promotion pipeline deliberately refuses PEFT candidates until the independent benchmark report importer and PEFT-specific immutable release workflow are implemented. End-user inference continues to load only a release whose manifest explicitly sets `immutable_release: true`.

The base model is loaded by its Hugging Face model identifier at inference time; ensure the serving host has network access or a pre-populated model cache, sufficient RAM/VRAM, and an appropriate Hugging Face cache volume. The saved tokenizer and adapter are loaded locally from the immutable release.
