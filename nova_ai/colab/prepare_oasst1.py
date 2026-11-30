#!/usr/bin/env python3
"""Prepare OpenAssistant OASST1 as NOVA chat JSONL."""
from __future__ import annotations
import argparse, hashlib, json, random, re
from pathlib import Path
from typing import Any
from datasets import load_dataset

DATASET_ID = "OpenAssistant/oasst1"
DATASET_LICENSE = "Apache-2.0"
DATASET_URL = "https://huggingface.co/datasets/OpenAssistant/oasst1"

def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()

def flagged(labels: Any, detoxify: Any) -> bool:
    if isinstance(labels, dict):
        names, values = labels.get("name", []), labels.get("value", [])
        if isinstance(names, list) and isinstance(values, list):
            label_map = dict(zip(names, values))
            for key in ("spam", "pii", "not_appropriate", "hate_speech", "sexual_content"):
                try:
                    if float(label_map.get(key, 0) or 0) >= 0.5:
                        return True
                except (TypeError, ValueError):
                    pass
    if isinstance(detoxify, dict):
        for key, limit in (("severe_toxicity", 0.2), ("identity_attack", 0.25),
                           ("threat", 0.2), ("sexual_explicit", 0.2)):
            try:
                if float(detoxify.get(key, 0) or 0) >= limit:
                    return True
            except (TypeError, ValueError):
                pass
    return False

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-train-examples", type=int, default=5000)
    parser.add_argument("--max-validation-examples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--languages", default="en")
    args = parser.parse_args()
    if args.max_train_examples < 1 or args.max_validation_examples < 1:
        raise ValueError("Example limits must both be positive.")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    languages = {part.strip() for part in args.languages.split(",") if part.strip()}

    print(f"Loading {DATASET_ID} from Hugging Face Hub...")
    dataset = load_dataset(DATASET_ID, split="train")
    rows = [dict(row) for row in dataset]
    by_id = {row.get("message_id"): row for row in rows if row.get("message_id")}
    print(f"Loaded {len(rows):,} messages.")

    candidates, seen = [], set()
    for row in rows:
        if row.get("role") != "assistant" or row.get("lang") not in languages:
            continue
        if row.get("deleted") is True or row.get("review_result") is not True or row.get("rank") is None:
            continue
        if flagged(row.get("labels"), row.get("detoxify")):
            continue
        chain, current, visited = [], row, set()
        while current and current.get("message_id") not in visited and len(chain) < 8:
            visited.add(current.get("message_id"))
            role, content = current.get("role"), clean_text(current.get("text"))
            if (role not in ("prompter", "assistant") or not content or len(content) > 6000
                    or current.get("deleted") is True or current.get("lang") not in languages
                    or flagged(current.get("labels"), current.get("detoxify"))):
                chain = []
                break
            chain.append({"role": "user" if role == "prompter" else "assistant", "content": content})
            parent_id = current.get("parent_id")
            current = by_id.get(parent_id) if parent_id else None
        chain.reverse()
        if len(chain) < 2 or chain[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in chain):
            continue
        if chain[-1]["content"] != clean_text(row.get("text")):
            continue
        digest = hashlib.sha256(json.dumps(chain, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        tree_id = str(row.get("message_tree_id") or row.get("message_id"))
        bucket = int(hashlib.sha256(tree_id.encode("utf-8")).hexdigest()[:8], 16) % 10
        candidates.append((bucket, digest, {"messages": chain}))

    if len(candidates) < 50:
        raise RuntimeError(f"Only {len(candidates)} clean examples survived filtering; refusing to create a tiny dataset.")
    validation = [item for item in candidates if item[0] == 0]
    training = [item for item in candidates if item[0] != 0]
    rng = random.Random(args.seed)
    rng.shuffle(training)
    rng.shuffle(validation)
    train_rows = [item[2] for item in training[:args.max_train_examples]]
    validation_rows = [item[2] for item in validation[:args.max_validation_examples]]
    if len(train_rows) < 100 or len(validation_rows) < 20:
        raise RuntimeError(f"Insufficient split: train={len(train_rows)}, validation={len(validation_rows)}.")

    def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    train_path, validation_path = out_dir / "train.jsonl", out_dir / "validation.jsonl"
    write_jsonl(train_path, train_rows)
    write_jsonl(validation_path, validation_rows)
    metadata = {
        "dataset_id": DATASET_ID, "dataset_url": DATASET_URL,
        "dataset_license": DATASET_LICENSE,
        "license_source": "Hugging Face dataset card; verify terms before commercial release.",
        "license_verified_by_nova": False, "languages": sorted(languages),
        "source_messages_loaded": len(rows), "clean_examples_found": len(candidates),
        "train_examples": len(train_rows), "validation_examples": len(validation_rows),
        "split_strategy": "conversation-tree hash; validation bucket 0 of 10",
        "filters": ["assistant messages", "requested languages", "review_result=true",
                    "deleted=false", "rank present", "selected safety/PII flags excluded",
                    "exact conversation deduplication"],
        "train_file": train_path.name, "validation_file": validation_path.name, "seed": args.seed
    }
    (out_dir / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Created: {train_path} and {validation_path}")

if __name__ == "__main__":
    main()
