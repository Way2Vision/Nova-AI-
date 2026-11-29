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
