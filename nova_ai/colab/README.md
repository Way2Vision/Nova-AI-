# NOVA AI — Google Colab QLoRA starter

This workflow fine-tunes an openly licensed instruction model on a Colab GPU and saves a **candidate adapter**. It is deliberately separate from NOVA's custom PyTorch Transformer checkpoints and from the production model pointer.

## Why this first model

Default base model: [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Its Hugging Face model card currently identifies the license as Apache-2.0. It is a manageable first experiment for a Colab T4 with 4-bit QLoRA. It is not a ChatGPT-equivalent model. Check the upstream model card and license before every commercial deployment.

## 1. Prepare your data

Create two UTF-8 JSONL files in Google Drive:

- `MyDrive/NOVA/training/train.jsonl`
- `MyDrive/NOVA/training/validation.jsonl`

One JSON object per line. Preferred conversational format:

```json
{"messages":[{"role":"user","content":"Explain photosynthesis simply."},{"role":"assistant","content":"Photosynthesis is the process..."}]}
```

Or instruction format:

```json
{"instruction":"Explain photosynthesis simply.","input":"","output":"Photosynthesis is the process..."}
```

Use your own content, public-domain material, or datasets whose terms explicitly permit model training. Keep personal, confidential, medical, customer, and other sensitive data out unless you have a lawful basis and explicit authorization. Do not mix the validation set into training. Deduplicate near-identical examples and manually inspect quality. The `--dataset-license` argument records your declaration; NOVA does not independently verify legal rights.

For the first smoke test, use at least 100 clean training examples and 20 separate validation examples. That is only a pipeline test, not enough data for meaningful model improvement. A serious instruction-tuning run needs a much larger, diverse, high-quality corpus.

## 2. Run in Google Colab

Open `NOVA_Colab_QLoRA.ipynb` from this folder in Colab. Select **Runtime → Change runtime type → T4 GPU** (or another CUDA GPU), then run cells from top to bottom.

The notebook installs dependencies, clones this branch, mounts Drive, checks GPU availability, and runs `finetune_qlora.py`. Default training settings are intentionally conservative for a T4:
- 4-bit NF4 quantization
- LoRA rank 16
- 1,024-token maximum sequence
- micro-batch 1 and gradient accumulation 8
- one epoch for the initial experiment

Increase sequence length, batch size, epochs, or model size only after checking GPU memory and validation results. Colab runtimes are temporary; save the finished candidate directory to Drive before disconnecting.

## 3. Candidate outputs

The run creates:
- `adapter/` — PEFT LoRA adapter weights and config
- `tokenizer/` — matching tokenizer files
- `candidate_manifest.json` — base model, dataset hashes/declaration, hyperparameters, GPU, and evaluation metrics
- `trainer_checkpoints/` — intermediate Trainer checkpoints (best to keep only when needed)

The manifest is marked `candidate_not_published`. This workflow does not write to NOVA's production checkpoint pointer and does not make the adapter available to end users.

## 4. Evaluate before considering publication

Compare the base model and adapter on the same held-out prompt set. Review:
- instruction following and answer relevance
- factual correctness and hallucinations
- reasoning/math with answer verification
- code generation with executable tests
- safety and refusal behavior
- English and Indian-language prompts relevant to your target users
- latency and memory use

A lower validation loss alone does not prove better assistant quality. Reject runs that regress on any critical benchmark. Keep the base model and previous production release available for rollback.

## 5. Important integration boundary

The current NOVA application inference engine loads NOVA-native checkpoint formats and an immutable published-release registry. A Hugging Face PEFT adapter is a different artifact format. **Do not point the existing production checkpoint setting at this adapter.** The next engineering phase must add a Hugging Face/PEFT inference provider, adapter artifact storage and checksum verification, benchmark-report ingestion, and an admin-only publication path that creates an immutable release. Until that integration is implemented and tested, the Colab output is a research candidate only.

## CLI equivalent

After installing the notebook dependencies and cloning the repo:

```bash
python nova_ai/colab/finetune_qlora.py \
  --train-file /content/drive/MyDrive/NOVA/training/train.jsonl \
  --validation-file /content/drive/MyDrive/NOVA/training/validation.jsonl \
  --output-dir /content/nova_candidate \
  --dataset-name nova-curated-instructions-v1 \
  --dataset-license "ENTER VERIFIED DATASET LICENSE / PERMISSION BASIS"
```
