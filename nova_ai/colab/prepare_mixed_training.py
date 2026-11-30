#!/usr/bin/env python3
"""Build a mixed NOVA training corpus from existing OASST1 files + GSM8K.

GSM8K's official test split is never loaded. A deterministic subset of its
official train split is partitioned into train/validation. NOVA-authored
targeted examples are training-only. Outputs JSONL compatible with
finetune_qlora.py plus a provenance manifest.
"""
from __future__ import annotations
import argparse, hashlib, json, random, re
from pathlib import Path
from datasets import load_dataset

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if "messages" not in row:
                    raise ValueError(f"{path}:{n}: missing messages")
                rows.append(row)
    return rows

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.casefold()).strip()

def clean_gsm_answer(answer: str) -> str:
    # Remove GSM8K's inline calculator annotations while retaining the worked steps.
    answer = re.sub(r"<<.*?>>", "", answer)
    answer = re.sub(r"\n####\s*", "\nFinal answer: ", answer).strip()
    return answer

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--oasst-train-file", type=Path, required=True)
    p.add_argument("--oasst-validation-file", type=Path, required=True)
    p.add_argument("--targeted-file", type=Path, default=Path(__file__).with_name("nova_targeted_examples.jsonl"))
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-gsm8k-train", type=int, default=1500)
    p.add_argument("--max-gsm8k-validation", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.max_gsm8k_train < 1 or args.max_gsm8k_validation < 1:
        raise ValueError("GSM8K train and validation limits must both be positive")

    print("[NOVA DATA 1/6] Reading existing OASST1 splits...", flush=True)
    oasst_train = read_jsonl(args.oasst_train_file)
    oasst_val = read_jsonl(args.oasst_validation_file)
    targeted = read_jsonl(args.targeted_file)
    print(f"  OASST1 train={len(oasst_train):,}; validation={len(oasst_val):,}; targeted={len(targeted):,}", flush=True)

    print("[NOVA DATA 2/6] Loading GSM8K official train split (not its test split)...", flush=True)
    gsm = load_dataset("openai/gsm8k", "main", split="train")
    required = {"question", "answer"}
    if not required.issubset(set(gsm.column_names)):
        raise ValueError(f"Unexpected GSM8K columns: {gsm.column_names}")
    gsm = gsm.shuffle(seed=args.seed)
    need = args.max_gsm8k_train + args.max_gsm8k_validation
    if len(gsm) < need:
        raise ValueError(f"GSM8K train split has {len(gsm)} rows; {need} requested")
    selected = gsm.select(range(need))

    print("[NOVA DATA 3/6] Converting math problems to assistant conversations...", flush=True)
    math_train, math_val = [], []
    for i, item in enumerate(selected):
        row = {
            "messages": [
                {"role": "user", "content": "Solve this math word problem. Show concise, correct steps and state the final answer clearly.\n\n" + item["question"].strip()},
                {"role": "assistant", "content": clean_gsm_answer(item["answer"])},
            ],
            "metadata": {"source": "openai/gsm8k", "license": "MIT", "split_seed": args.seed},
        }
        (math_train if i < args.max_gsm8k_train else math_val).append(row)

    print("[NOVA DATA 4/6] Removing exact prompt duplicates across splits...", flush=True)
    train_rows = oasst_train + math_train + targeted
    val_rows = oasst_val + math_val
    train_prompts = {normalize(m["content"]) for row in train_rows for m in row["messages"] if m.get("role") == "user"}
    before = len(val_rows)
    val_rows = [
        row for row in val_rows
        if not any(normalize(m["content"]) in train_prompts for m in row["messages"] if m.get("role") == "user")
    ]
    removed_val = before - len(val_rows)
    # Remove exact duplicate prompts within each split, retaining first occurrence.
    def dedupe(rows):
        seen, out = set(), []
        for row in rows:
            prompt = "\n".join(normalize(m["content"]) for m in row["messages"] if m.get("role") == "user")
            if prompt and prompt not in seen:
                seen.add(prompt)
                out.append({"messages": row["messages"]})
        return out
    train_rows = dedupe(train_rows)
    val_rows = dedupe(val_rows)
    random.Random(args.seed).shuffle(train_rows)
    random.Random(args.seed + 1).shuffle(val_rows)
    if not train_rows or not val_rows:
        raise ValueError("Prepared train or validation split is empty")

    print("[NOVA DATA 5/6] Writing JSONL and provenance manifest...", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.jsonl"
    val_path = args.output_dir / "validation.jsonl"
    def write(path, rows):
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
    write(train_path, train_rows)
    write(val_path, val_rows)
    manifest = {
        "dataset_name": "NOVA mixed quality dataset v2",
        "status": "prepared_not_trained_not_published",
        "seed": args.seed,
        "sources": [
            {"name": "OpenAssistant/oasst1", "declared_license": "Apache-2.0; verify source terms before commercial use", "role": "general assistant conversations"},
            {"name": "openai/gsm8k", "declared_license": "MIT per official Hugging Face dataset card", "role": "multi-step arithmetic reasoning", "official_test_split_used": False},
            {"name": "NOVA-authored targeted examples", "declared_license": "original examples authored for this project", "role": "math, logic, code, science, classification, instruction following"},
        ],
        "counts": {
            "oasst_train_input": len(oasst_train), "oasst_validation_input": len(oasst_val),
            "gsm8k_train_added": len(math_train), "gsm8k_validation_added": len(math_val),
            "targeted_train_added": len(targeted), "train_output": len(train_rows),
            "validation_output": len(val_rows), "validation_exact_prompt_duplicates_removed": removed_val,
        },
        "files": {"train.jsonl_sha256": sha256(train_path), "validation.jsonl_sha256": sha256(val_path)},
        "limitations": [
            "Exact prompt deduplication does not detect semantic near-duplicates.",
            "Review a sample of converted examples before training.",
            "The official GSM8K test split is reserved for evaluation and is not included in either output.",
            "This dataset is not a guarantee of improved general assistant quality.",
        ],
    }
    (args.output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[NOVA DATA 6/6] Dataset ready.", flush=True)
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    print(f"Train: {train_path} ({train_path.stat().st_size:,} bytes)", flush=True)
    print(f"Validation: {val_path} ({val_path.stat().st_size:,} bytes)", flush=True)
    print(f"Manifest: {args.output_dir / 'dataset_manifest.json'}", flush=True)

if __name__ == "__main__":
    main()
