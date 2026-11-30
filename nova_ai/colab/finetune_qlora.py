#!/usr/bin/env python3
"""QLoRA instruction fine-tuning for NOVA AI on a Colab GPU.

Input JSONL rows must contain either:
  {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
or {"instruction":"...", "output":"..."}.

This creates a Hugging Face PEFT adapter candidate. It does NOT publish it to
NOVA production and it does not modify NOVA's custom Transformer checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

print("[NOVA 1/8] Importing PyTorch and training libraries...", flush=True)
import torch
print(f"[NOVA 2/8] PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}", flush=True)
print("[NOVA 3/8] Importing datasets, PEFT, and Transformers...", flush=True)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if "messages" not in item:
                instruction = str(item.get("instruction", "")).strip()
                output = str(item.get("output", "")).strip()
                extra = str(item.get("input", "")).strip()
                if not instruction or not output:
                    raise ValueError(f"{path}:{line_number}: expected messages or instruction/output")
                user_text = instruction + (f"\n\nContext:\n{extra}" if extra else "")
                item["messages"] = [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": output},
                ]
            messages = item["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{path}:{line_number}: messages must contain user and assistant turns")
            if messages[-1].get("role") != "assistant" or not str(messages[-1].get("content", "")).strip():
                raise ValueError(f"{path}:{line_number}: final message must be a non-empty assistant response")
            if not any(m.get("role") == "user" for m in messages):
                raise ValueError(f"{path}:{line_number}: at least one user message is required")
            rows.append({"messages": messages})
    if not rows:
        raise ValueError(f"No usable training examples found in {path}")
    return rows


def tokenize_rows(rows: list[dict[str, Any]], tokenizer: Any, max_length: int) -> Dataset:
    encoded = []
    for row in rows:
        messages = row["messages"]
        full_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
        )
        prompt_ids = tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True,
        )
        full_ids = list(full_ids[:max_length])
        prompt_length = min(len(prompt_ids), len(full_ids))
        if len(full_ids) < 2 or prompt_length >= len(full_ids):
            continue
        labels = list(full_ids)
        labels[:prompt_length] = [-100] * prompt_length
        encoded.append({
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        })
    if not encoded:
        raise ValueError("All examples were empty or too long after prompt masking; inspect data/max_length.")
    return Dataset.from_list(encoded)


class CausalLMCollator:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(row["input_ids"]) for row in features)
        pad_id = self.tokenizer.pad_token_id
        input_ids, attention_masks, labels = [], [], []
        for row in features:
            pad = max_len - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [pad_id] * pad)
            attention_masks.append(row["attention_mask"] + [0] * pad)
            labels.append(row["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--validation-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-license", required=True,
                        help="Declared dataset license/permission basis; this is an attestation, not legal verification.")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. In Colab select Runtime > Change runtime type > T4 GPU.")
    if args.max_length < 128 or args.max_length > 4096:
        raise ValueError("--max-length must be between 128 and 4096 for this starter workflow.")

    train_path = Path(args.train_file).resolve()
    val_path = Path(args.validation_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[NOVA 4/8] Reading prepared JSONL datasets...", flush=True)
    train_rows = load_rows(train_path)
    val_rows = load_rows(val_path)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Training examples: {len(train_rows)} | validation examples: {len(val_rows)}", flush=True)

    print(f"[NOVA 5/8] Downloading/loading tokenizer: {args.base_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[NOVA 5/8] Tokenizer ready. Tokenizing training and validation examples...", flush=True)
    train_data = tokenize_rows(train_rows, tokenizer, args.max_length)
    val_data = tokenize_rows(val_rows, tokenizer, args.max_length)
    print(f"[NOVA 5/8] Tokenization complete: {len(train_data)} train / {len(val_data)} validation.", flush=True)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    print(f"[NOVA 6/8] Downloading/loading 4-bit base model: {args.base_model}. This can take several minutes on Colab.", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=False,
    )
    print("[NOVA 6/8] Base model loaded. Preparing it for QLoRA...", flush=True)
    model.config.use_cache = False
    # Disable activation/gradient checkpointing for this starter T4 workflow.
    # The previous run showed a re-entrant checkpoint autograd failure even though
    # non-reentrant kwargs were supplied. At 1.5B parameters and batch size 1,
    # first prioritize a correct backward pass; reduce max_length if VRAM is tight.
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=False,
    )
    lora = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    print("[NOVA 7/8] Attaching LoRA adapters...", flush=True)
    model = get_peft_model(model, lora)
    # Do not enable input gradients: checkpointing is deliberately disabled.
    # Verify that PEFT actually exposed trainable adapter parameters.
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found after get_peft_model().")
    model.print_trainable_parameters()

    # Run one real forward/backward probe before starting the long Trainer job.
    # This catches disconnected autograd graphs immediately instead of wasting
    # an entire training run.
    print("[NOVA 7/8] Running one-batch forward/backward gradient preflight...", flush=True)
    probe_batch = CausalLMCollator(tokenizer)([train_data[0]])
    probe_device = model.get_input_embeddings().weight.device
    probe_batch = {key: value.to(probe_device) for key, value in probe_batch.items()}
    model.train()
    probe_output = model(**probe_batch)
    if probe_output.loss is None or not probe_output.loss.requires_grad:
        raise RuntimeError(
            "QLoRA preflight failed: loss has no gradient. "
            "Check trainable adapter parameters and model/PEFT versions."
        )
    probe_output.loss.backward()
    if not any(parameter.grad is not None for parameter in trainable):
        raise RuntimeError(
            "QLoRA preflight failed: backward completed but no LoRA parameter received gradients."
        )
    model.zero_grad(set_to_none=True)
    del probe_output, probe_batch
    torch.cuda.empty_cache()
    print("QLoRA autograd preflight passed: LoRA gradients are connected.")

    training_args = TrainingArguments(
        output_dir=str(output_dir / "trainer_checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=False,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=CausalLMCollator(tokenizer),
    )
    print("[NOVA 8/8] Starting Trainer.train(); progress will appear below.", flush=True)
    trainer.train()
    metrics = trainer.evaluate()
    model.save_pretrained(output_dir / "adapter")
    tokenizer.save_pretrained(output_dir / "tokenizer")

    manifest = {
        "artifact_type": "nova_hf_peft_adapter_candidate",
        "status": "candidate_not_published",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_model": args.base_model,
        "base_model_license": "Apache-2.0 (verify current upstream model card before commercial use)",
        "dataset_name": args.dataset_name,
        "dataset_license_declaration": args.dataset_license,
        "dataset_license_verified_by_nova": False,
        "train_file_sha256": sha256_file(train_path),
        "validation_file_sha256": sha256_file(val_path),
        "train_examples": len(train_rows),
        "validation_examples": len(val_rows),
        "tokenized_train_examples": len(train_data),
        "tokenized_validation_examples": len(val_data),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "lora_rank": args.lora_rank,
        "evaluation_metrics": metrics,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "notes": "Adapter only. Must pass NOVA's independent benchmark and admin publication workflow before serving users.",
    }
    (output_dir / "candidate_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(output_dir), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
