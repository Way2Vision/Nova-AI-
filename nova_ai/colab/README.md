# NOVA AI — Google Colab QLoRA starter

This workflow prepares a public starter corpus from Hugging Face, fine-tunes an openly licensed instruction model on a Colab GPU, and saves a candidate adapter. It is separate from NOVA's custom PyTorch checkpoints and production model pointer.

## What the notebook does

Open the Colab notebook and run cells top to bottom. It checks the GPU, installs training packages, clones this branch, downloads and prepares OpenAssistant OASST1, writes train/validation JSONL and metadata files to Drive, runs QLoRA, and saves the candidate adapter to Drive. You do not need to create or upload notes for the starter run.

## Training corpus

The initial source is OpenAssistant OASST1: https://huggingface.co/datasets/OpenAssistant/oasst1 . Its Hugging Face dataset card lists Apache-2.0 and describes a human-generated, human-annotated assistant conversation corpus. The preparation script filters reviewed English assistant messages, selected flagged/deleted content, reconstructs conversation context, deduplicates, and splits by conversation tree to reduce leakage.

The notebook caps the first run at 5,000 training and 500 validation examples. This is a starter experiment, not enough to create a ChatGPT-equivalent assistant. Verify all applicable terms before commercial use; the script records the source and license declaration but does not provide legal verification. Do not scrape Google Search pages indiscriminately or include personal/confidential data.

Hugging Face Datasets loading documentation: https://huggingface.co/docs/datasets/loading

## Base model and training settings

Default base model: Qwen2.5-1.5B-Instruct: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct . Its model card identifies Apache-2.0. Recheck upstream terms before deployment.

- 4-bit NF4 quantization
- LoRA rank 16
- 1,024-token maximum sequence
- micro-batch 1 and gradient accumulation 8
- one epoch for the initial experiment

If a T4 reports CUDA out-of-memory, reduce maximum sequence length to 512 first. Colab hardware availability and runtime lifetimes vary; save data and candidate outputs to Drive. Official Colab FAQ: https://research.google.com/colaboratory/faq.html

## Candidate outputs

- adapter/ — PEFT LoRA adapter weights and config
- tokenizer/ — matching tokenizer files
- candidate_manifest.json — base model, dataset hashes/declaration, hyperparameters, GPU, and evaluation metrics
- trainer_checkpoints/ — intermediate Trainer checkpoints

The manifest is marked candidate_not_published. This workflow does not change NOVA's production checkpoint pointer and does not make the adapter available to end users.

## Evaluate before considering publication

Compare the base model and adapter on the same held-out benchmark. Review instruction following, factual correctness, reasoning/math with verified answers, code generation with executable tests, safety/refusal behavior, English and Indian-language prompts, latency, and memory use. A lower validation loss alone does not prove better assistant quality.

## Important integration boundary

The current NOVA inference engine loads NOVA-native checkpoint formats and an immutable published-release registry. A Hugging Face PEFT adapter is a different artifact format. Do not point the existing production checkpoint setting at this adapter. The next engineering phase must add a Hugging Face/PEFT inference provider, adapter artifact storage and checksum verification, benchmark-report ingestion, and an admin-only publication path that creates an immutable release.
