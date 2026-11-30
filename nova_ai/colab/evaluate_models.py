#!/usr/bin/env python3
"""Fair, sequential base-vs-PEFT evaluation for NOVA's Qwen2.5-1.5B candidates.

Loads one model at a time in 4-bit NF4, uses greedy decoding, and saves raw
answers plus objective checks. Open-ended/manual checks are deliberately not
presented as automated quality scores.
"""
from __future__ import annotations
import argparse, hashlib, json, re, statistics, time, gc
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_DEFAULT = "Qwen/Qwen2.5-1.5B-Instruct"

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.casefold()).strip()

def load_benchmark(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Benchmark must be a non-empty JSON array.")
    ids = [x.get("id") for x in data]
    if len(ids) != len(set(ids)):
        raise ValueError("Benchmark IDs must be unique.")
    return data

def extract_json(text: str):
    # Accept fenced JSON but reject arbitrary prose surrounding malformed JSON.
    candidate = text.strip()
    candidate = re.sub(r"^\s*```(?:json)?\s*", "", candidate, flags=re.I)
    candidate = re.sub(r"\s*```\s*$", "", candidate)
    try:
        return json.loads(candidate)
    except Exception:
        return None

def score_answer(item: dict, answer: str) -> dict:
    kind = item.get("check", "manual")
    if kind == "manual":
        return {"method": "human_review", "eligible": False, "passed": None}
    if kind == "contains":
        haystack = norm(answer)
        expected = item.get("expected", [])
        passed = bool(expected) and all(re.search(r"(?<![a-z0-9])" + re.escape(norm(str(x))) + r"(?![a-z0-9])", haystack) is not None for x in expected)
        return {"method": "required_text_presence", "eligible": True, "passed": passed,
                "expected_fragments": expected}
    if kind == "json_keys":
        parsed = extract_json(answer)
        required = item.get("expected", [])
        passed = isinstance(parsed, dict) and all(k in parsed for k in required)
        if passed:
            passed = parsed.get("name") == "NOVA" and parsed.get("language") == "English" and parsed.get("beginner_friendly") is True
        return {"method": "json_parse_and_values", "eligible": True, "passed": bool(passed),
                "required_keys": required}
    raise ValueError(f"Unknown check type: {kind}")

def build_model(base_model: str, adapter_dir: Path | None):
    qconfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=qconfig, device_map="auto",
        torch_dtype=torch.float16, trust_remote_code=False,
    )
    if adapter_dir is not None:
        if not (adapter_dir / "adapter_config.json").is_file() or not (adapter_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"Adapter files missing in {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    return model, tokenizer

def generate(model, tokenizer, item: dict, max_new_tokens: int) -> tuple[str, float]:
    messages = item.get("messages")
    if messages is None:
        messages = [{"role": "user", "content": item["prompt"]}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt")
    device = model.get_input_embeddings().weight.device
    encoded = {k: v.to(device) for k, v in encoded.items()}
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **encoded, max_new_tokens=max_new_tokens, do_sample=False,
            use_cache=True, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    new_tokens = output[0, encoded["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), elapsed

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", required=True)
    p.add_argument("--experiment-001", required=True, help="Candidate 001 directory containing adapter/")
    p.add_argument("--experiment-002", required=True, help="Candidate 002 directory containing adapter/")
    p.add_argument("--output-dir", required=True, help="Must be a new, empty/nonexistent directory.")
    p.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    p.add_argument("--max-new-tokens", type=int, default=256)
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. In Colab choose Runtime > Change runtime type > T4 GPU.")
    if args.max_new_tokens < 32 or args.max_new_tokens > 1024:
        raise ValueError("--max-new-tokens must be between 32 and 1024.")

    benchmark_path = Path(args.benchmark).resolve()
    e1 = Path(args.experiment_001).resolve()
    e2 = Path(args.experiment_002).resolve()
    out = Path(args.output_dir).resolve()
    for candidate in (e1, e2):
        manifest = candidate / "candidate_manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Candidate manifest missing: {manifest}")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("status") != "candidate_not_published":
            raise ValueError(f"Unexpected candidate status in {manifest}")
        if data.get("base_model") != args.base_model:
            raise ValueError(f"Base-model mismatch in {manifest}: {data.get('base_model')}")
    if out.exists():
        raise FileExistsError(f"Output directory already exists; refusing to overwrite: {out}")
    out.mkdir(parents=True)

    tests = load_benchmark(benchmark_path)
    configs = [
        ("base", None),
        ("experiment_001", e1 / "adapter"),
        ("experiment_002", e2 / "adapter"),
    ]
    all_results = []
    for label, adapter in configs:
        print(f"\n[NOVA EVAL] Loading {label}...", flush=True)
        model, tokenizer = build_model(args.base_model, adapter)
        for index, item in enumerate(tests, 1):
            answer, seconds = generate(model, tokenizer, item, args.max_new_tokens)
            score = score_answer(item, answer)
            row = {
                "model": label, "id": item["id"], "category": item["category"],
                "prompt": item.get("prompt", item.get("messages")),
                "answer": answer, "latency_seconds": round(seconds, 3),
                "output_characters": len(answer), "score": score,
            }
            all_results.append(row)
            status = ("PASS" if score["passed"] else "FAIL") if score["eligible"] else "HUMAN"
            print(f"[{label}] {index}/{len(tests)} {item['id']} {status} {seconds:.1f}s", flush=True)
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    (out / "raw_results.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_results), encoding="utf-8"
    )
    summary = {"created_at": datetime.now(timezone.utc).isoformat(),
               "base_model": args.base_model, "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens},
               "benchmark_sha256": sha256(benchmark_path), "benchmark_questions": len(tests),
               "candidate_manifests": {
                   "experiment_001": sha256(e1 / "candidate_manifest.json"),
                   "experiment_002": sha256(e2 / "candidate_manifest.json")},
               "models": {}}
    for label, _ in configs:
        rows = [r for r in all_results if r["model"] == label]
        eligible = [r for r in rows if r["score"]["eligible"]]
        passed = sum(1 for r in eligible if r["score"]["passed"])
        categories = {}
        for category in sorted({r["category"] for r in rows}):
            group = [r for r in rows if r["category"] == category]
            auto = [r for r in group if r["score"]["eligible"]]
            categories[category] = {
                "questions": len(group), "auto_checked": len(auto),
                "auto_passed": sum(1 for r in auto if r["score"]["passed"]),
                "auto_score": (sum(1 for r in auto if r["score"]["passed"]) / len(auto)) if auto else None,
                "human_review_required": sum(1 for r in group if not r["score"]["eligible"]),
            }
        summary["models"][label] = {
            "auto_checked": len(eligible), "auto_passed": passed,
            "auto_score": (passed / len(eligible)) if eligible else None,
            "human_review_required": len(rows) - len(eligible),
            "mean_latency_seconds": round(statistics.mean(r["latency_seconds"] for r in rows), 3),
            "categories": categories,
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# NOVA model evaluation", "", f"- Date: {summary['created_at']}",
             f"- Benchmark questions: {len(tests)}", "- Decoding: greedy (do_sample=false)",
             f"- Maximum new tokens: {args.max_new_tokens}", "",
             "> Automatic scores cover only simple deterministic checks. They are not an overall intelligence score. Manually review all HUMAN items and verify code with tests before drawing conclusions.", "",
             "| Model | Automatic checks passed | Automatic score | Mean latency | Human review |",
             "|---|---:|---:|---:|---:|"]
    for label, metrics in summary["models"].items():
        score = "n/a" if metrics["auto_score"] is None else f"{metrics['auto_score']:.1%}"
        lines.append(f"| {label} | {metrics['auto_passed']}/{metrics['auto_checked']} | {score} | {metrics['mean_latency_seconds']}s | {metrics['human_review_required']} |")
    lines += ["", "## Category breakdown"]
    for label, metrics in summary["models"].items():
        lines += ["", f"### {label}", "", "| Category | Questions | Auto passed | Auto checked | Human review |", "|---|---:|---:|---:|---:|"]
        for category, m in metrics["categories"].items():
            lines.append(f"| {category} | {m['questions']} | {m['auto_passed']} | {m['auto_checked']} | {m['human_review_required']} |")
    lines += ["", "## Interpretation", "",
              "- Do not treat validation loss as a capability score.",
              "- Compare the same question IDs across all three models in raw_results.jsonl.",
              "- Review every answer, especially reasoning, factuality, instruction-following, and multi-turn tasks.",
              "- Run actual unit tests for generated code; this script does not execute model-generated code.",
              "- Do not publish a candidate based on this report alone."]
    (out / "evaluation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[NOVA EVAL] Finished. Results saved to {out}", flush=True)
    print(json.dumps(summary["models"], indent=2), flush=True)

if __name__ == "__main__":
    main()
