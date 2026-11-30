# NOVA AI — Next quality-focused training experiment

This experiment builds on the first OASST1 run and addresses weaknesses found in NOVA's held-out tests. It adds a deterministic sample of GSM8K arithmetic reasoning and a small set of original targeted examples for code, logic, science, classification, and strict instruction following.

## Important safety boundary

- Keep the first candidate `NOVA-Experiment-001` unchanged.
- This produces a new candidate only. It does not publish or replace production.
- GSM8K's official test split is not downloaded or used by this builder.
- The 12-question NOVA regression benchmark remains separate. Do not add its prompts or answers to training.
- Exact duplicate removal does not detect paraphrase/semantic leakage; manually review samples before training.
- The GSM8K dataset card lists MIT. OASST1's card lists Apache-2.0; verify all upstream terms before commercial use.

## Colab steps

Run after the existing OASST1 preparation cell has produced:

- `/content/nova_data/train.jsonl`
- `/content/nova_data/validation.jsonl`

Clone this branch or pull it into the repository in Colab, then run:

```python
!python -u /content/Nova-AI/nova_ai/colab/prepare_mixed_training.py \
  --oasst-train-file /content/nova_data/train.jsonl \
  --oasst-validation-file /content/nova_data/validation.jsonl \
  --output-dir /content/drive/MyDrive/NOVA/training/quality_v2 \
  --max-gsm8k-train 1500 \
  --max-gsm8k-validation 200 \
  --seed 42
```

If the repository was cloned into another folder, change only the script path. The builder writes `train.jsonl`, `validation.jsonl`, and `dataset_manifest.json`.

## Start a separate training candidate

Use the same script and conservative T4 settings as Experiment 001, but point it at the new dataset:

```python
!python -u /content/Nova-AI/nova_ai/colab/finetune_qlora.py \
  --train-file /content/drive/MyDrive/NOVA/training/quality_v2/train.jsonl \
  --validation-file /content/drive/MyDrive/NOVA/training/quality_v2/validation.jsonl \
  --output-dir /content/drive/MyDrive/NOVA/candidates/experiment_002_quality_v2 \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --dataset-name NOVA-OASST1-GSM8K-Targeted-v2 \
  --dataset-license "OASST1 Apache-2.0 declared; GSM8K MIT; verify upstream terms" \
  --max-length 1024 --epochs 1 --learning-rate 2e-4 --lora-rank 16
```

The training script should save a new candidate manifest. Keep the previous candidate intact.

## After training

1. Confirm the process exits with code 0 and the candidate contains adapter weights, tokenizer, and candidate manifest.
2. Load the adapter and run the same regression benchmark on both base and adapter. Use identical prompts, generation settings, and a sufficiently large output-token limit to avoid truncation.
3. Run executable Python tests for code questions; use a calculator or exact expected values for arithmetic; score format compliance separately from factual correctness.
4. Record per-question results. Do not publish if math, factual accuracy, safety, or instruction-following regresses.
5. Do not treat validation loss as proof of quality. This remains a small-model research experiment, not a ChatGPT-equivalent model.
