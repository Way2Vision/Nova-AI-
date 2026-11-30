"""Import, human approval, and immutable publishing for Hugging Face PEFT candidates."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import uuid
from typing import Any


def _managed_path(raw: str | Path, runs_root: Path, label: str) -> Path:
    path = Path(raw).expanduser().resolve()
    try:
        path.relative_to(runs_root.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} must be inside NOVA's managed artifacts/runs directory.") from exc
    if path == runs_root.resolve():
        raise ValueError(f"{label} must identify a directory below artifacts/runs.")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is missing or invalid JSON.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object.")
    return value


def import_peft_evaluation_report(
    *,
    store: Any,
    artifacts_dir: Path,
    candidate_dir: str | Path,
    results_dir: str | Path,
    model_label: str,
    user_id: str,
) -> dict[str, Any]:
    """Import raw Colab benchmark results as an unapproved NOVA evaluation report."""
    runs_root = (artifacts_dir / "runs").resolve()
    candidate = _managed_path(candidate_dir, runs_root, "Candidate directory")
    results = _managed_path(results_dir, runs_root, "Evaluation results directory")
    if not candidate.is_dir() or not results.is_dir():
        raise ValueError("Candidate and evaluation results directories must both exist.")
    if model_label not in {"experiment_001", "experiment_002"}:
        raise ValueError("model_label must be experiment_001 or experiment_002.")

    candidate_manifest_path = candidate / "candidate_manifest.json"
    candidate_manifest = _read_json(candidate_manifest_path, "Candidate manifest")
    run_manifest = _read_json(candidate / "run_manifest.json", "Registered candidate manifest")
    if run_manifest.get("model_format") != "huggingface_peft":
        raise ValueError("Selected model is not a registered Hugging Face PEFT candidate.")
    if run_manifest.get("immutable_release") is not False:
        raise ValueError("Evaluation import is only allowed for unpublished candidates.")
    current_manifest_hash = _sha256(candidate_manifest_path)
    if current_manifest_hash != run_manifest.get("candidate_manifest_sha256"):
        raise ValueError("Candidate manifest changed after registration; re-register this candidate.")

    summary_path = results / "summary.json"
    raw_path = results / "raw_results.jsonl"
    summary = _read_json(summary_path, "Evaluation summary")
    base_model = str(candidate_manifest.get("base_model") or "")
    if summary.get("base_model") != base_model:
        raise ValueError("Evaluation base model does not match the registered candidate.")
    expected_manifest_hash = (summary.get("candidate_manifests") or {}).get(model_label)
    if expected_manifest_hash != current_manifest_hash:
        raise ValueError("Evaluation results do not reference this exact candidate manifest.")

    benchmark_hash = str(summary.get("benchmark_sha256") or "")
    if len(benchmark_hash) != 64 or any(ch not in "0123456789abcdef" for ch in benchmark_hash.lower()):
        raise ValueError("Evaluation summary has an invalid benchmark SHA-256.")
    question_count = int(summary.get("benchmark_questions") or 0)
    if question_count < 1 or not raw_path.is_file():
        raise ValueError("Evaluation question count or raw results file is missing.")

    model_summary = (summary.get("models") or {}).get(model_label)
    if not isinstance(model_summary, dict):
        raise ValueError(f"Evaluation summary does not contain {model_label}.")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(raw_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed raw evaluation result at line {line_number}.") from exc
        if isinstance(row, dict) and row.get("model") == model_label:
            rows.append(row)
    ids = [str(row.get("id") or "") for row in rows]
    if len(rows) != question_count or any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Raw evaluation rows are incomplete or contain duplicate question IDs.")

    eligible_rows = [row for row in rows if (row.get("score") or {}).get("eligible") is True]
    manual_ids = sorted(
        str(row["id"]) for row in rows if (row.get("score") or {}).get("eligible") is False
    )
    passed = sum(1 for row in eligible_rows if (row.get("score") or {}).get("passed") is True)
    auto_checked = len(eligible_rows)
    auto_score = passed / auto_checked if auto_checked else None
    if int(model_summary.get("auto_checked", -1)) != auto_checked:
        raise ValueError("Evaluation summary auto_checked count does not match raw results.")
    if int(model_summary.get("auto_passed", -1)) != passed:
        raise ValueError("Evaluation summary auto_passed count does not match raw results.")
    if int(model_summary.get("human_review_required", -1)) != len(manual_ids):
        raise ValueError("Evaluation summary human-review count does not match raw results.")
    declared_score = model_summary.get("auto_score")
    if auto_score is None:
        if declared_score is not None:
            raise ValueError("Evaluation summary auto_score does not match raw results.")
    elif declared_score is None or abs(float(declared_score) - auto_score) > 1e-9:
        raise ValueError("Evaluation summary auto_score does not match raw results.")

    checkpoint = candidate / "adapter" / "adapter_config.json"
    tokenizer_dir = candidate / "tokenizer"
    if not checkpoint.is_file() or not tokenizer_dir.is_dir():
        raise ValueError("Registered candidate adapter or tokenizer is missing.")
    metrics = {
        "external_benchmark": {
            "model_label": model_label,
            "benchmark_sha256": benchmark_hash,
            "benchmark_questions": question_count,
            "candidate_manifest_sha256": current_manifest_hash,
            "auto_checked": auto_checked,
            "auto_passed": passed,
            "auto_score": auto_score,
            "human_review_required": len(manual_ids),
            "human_review_ids": manual_ids,
            "mean_latency_seconds": float(model_summary.get("mean_latency_seconds") or 0.0),
            "categories": model_summary.get("categories") or {},
            "results_dir": str(results),
        },
        "review": {"approved": False},
    }
    report = store.save_evaluation_report({
        "user_id": user_id,
        "model_name": str(run_manifest.get("model_name") or candidate.name),
        "checkpoint_path": str(checkpoint),
        "eval_loss": (candidate_manifest.get("evaluation_metrics") or {}).get("eval_loss"),
        "overall_score": float(auto_score * 100.0) if auto_score is not None else 0.0,
        "latency_ms": metrics["external_benchmark"]["mean_latency_seconds"] * 1000.0,
        "peak_rss_mb": 0.0,
        "metrics": metrics,
        "passed_gate": False,
    })
    store.upsert_model_version({
        "model_name": report["model_name"],
        "checkpoint_path": str(checkpoint),
        "tokenizer_path": str(tokenizer_dir),
        "train_type": "qlora",
        "step": 0,
        "train_loss": report.get("eval_loss"),
        "eval_score": report["overall_score"],
        "eval_report_id": report["id"],
        "status": "candidate",
    })
    store.log_audit(user_id, "model:import_peft_evaluation", report["id"], "ok", {
        "candidate": candidate.name,
        "model_label": model_label,
        "benchmark_sha256": benchmark_hash,
    })
    return report


def approve_peft_evaluation_report(
    *,
    store: Any,
    artifacts_dir: Path,
    report_id: str,
    user_id: str,
    reviewed_question_ids: list[str],
    human_review_passed: bool,
    human_review_notes: str,
    dataset_license_review_passed: bool,
    base_model_license_review_passed: bool,
    license_review_notes: str,
) -> dict[str, Any]:
    """Record an explicit administrator review; never infer approval from automated scores."""
    report = store.get_evaluation_report(report_id)
    if not report or Path(report.get("checkpoint_path", "")).name != "adapter_config.json":
        raise ValueError("A PEFT candidate evaluation report is required.")
    metrics = dict(report.get("metrics") or {})
    benchmark = dict(metrics.get("external_benchmark") or {})
    if not benchmark:
        raise ValueError("Evaluation report is missing validated external benchmark metadata.")
    runs_root = (artifacts_dir / "runs").resolve()
    candidate = _managed_path(Path(report["checkpoint_path"]).parent.parent, runs_root, "Candidate directory")
    manifest_path = candidate / "candidate_manifest.json"
    run_manifest = _read_json(candidate / "run_manifest.json", "Registered candidate manifest")
    if _sha256(manifest_path) != benchmark.get("candidate_manifest_sha256"):
        raise ValueError("Candidate manifest changed after evaluation; approval is blocked.")

    expected_ids = sorted(str(item) for item in benchmark.get("human_review_ids", []))
    supplied_ids = [str(item) for item in reviewed_question_ids]
    if len(supplied_ids) != len(set(supplied_ids)) or sorted(supplied_ids) != expected_ids:
        raise ValueError("Every human-review question must be reviewed exactly once before approval.")
    if human_review_passed is not True or not human_review_notes.strip() or len(human_review_notes.strip()) < 20:
        raise ValueError("Explicit human-review approval and review notes of at least 20 characters are required.")
    if dataset_license_review_passed is not True or base_model_license_review_passed is not True:
        raise ValueError("Dataset and base-model licensing must both be explicitly reviewed and approved.")
    if not license_review_notes.strip() or len(license_review_notes.strip()) < 20:
        raise ValueError("License review notes of at least 20 characters are required.")

    metrics["review"] = {
        "approved": True,
        "reviewed_by": user_id,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "human_review_passed": True,
        "human_review_notes": human_review_notes.strip(),
        "reviewed_question_ids": supplied_ids,
        "dataset_license_review_passed": True,
        "base_model_license_review_passed": True,
        "license_review_notes": license_review_notes.strip(),
    }
    approved = store.save_evaluation_report({
        "user_id": user_id,
        "model_name": report["model_name"],
        "checkpoint_path": report["checkpoint_path"],
        "eval_loss": report.get("eval_loss"),
        "perplexity": report.get("perplexity"),
        "overall_score": report["overall_score"],
        "latency_ms": report.get("latency_ms", 0.0),
        "peak_rss_mb": report.get("peak_rss_mb", 0.0),
        "metrics": metrics,
        "passed_gate": True,
    })
    store.upsert_model_version({
        "model_name": report["model_name"],
        "checkpoint_path": report["checkpoint_path"],
        "tokenizer_path": str(candidate / "tokenizer"),
        "train_type": "qlora",
        "step": 0,
        "train_loss": report.get("eval_loss"),
        "eval_score": report["overall_score"],
        "eval_report_id": approved["id"],
        "status": "candidate",
    })
    store.log_audit(user_id, "model:approve_peft_evaluation", approved["id"], "ok", {
        "human_reviewed_questions": len(supplied_ids),
        "license_reviewed": True,
    })
    return approved


def promote_peft_with_gate(
    *,
    store: Any,
    checkpoint_path: str,
    user_id: str,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Copy an approved PEFT candidate into an immutable release and promote it."""
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    runs_root = (artifacts_dir / "runs").resolve()
    candidate = _managed_path(checkpoint.parent.parent, runs_root, "Candidate directory")
    if checkpoint.name != "adapter_config.json" or checkpoint != (candidate / "adapter" / "adapter_config.json").resolve():
        raise ValueError("Invalid registered PEFT adapter checkpoint path.")
    versions = {item["checkpoint_path"]: item for item in store.list_model_versions()}
    version = versions.get(str(checkpoint))
    if not version:
        raise ValueError("PEFT candidate is not registered in the model registry.")
    report = store.get_evaluation_report(str(version.get("eval_report_id") or ""))
    if not report or report.get("passed_gate") is not True:
        raise ValueError("PEFT candidate has not passed explicit human and license review.")
    review = (report.get("metrics") or {}).get("review") or {}
    benchmark = (report.get("metrics") or {}).get("external_benchmark") or {}
    if not review.get("approved") or not review.get("dataset_license_review_passed") or not review.get("base_model_license_review_passed"):
        raise ValueError("PEFT publication requires explicit human and license review approval.")

    candidate_manifest_path = candidate / "candidate_manifest.json"
    candidate_manifest = _read_json(candidate_manifest_path, "Candidate manifest")
    candidate_hash = _sha256(candidate_manifest_path)
    if candidate_hash != benchmark.get("candidate_manifest_sha256"):
        raise ValueError("Candidate manifest changed after evaluation; publication is blocked.")
    source_manifest = _read_json(candidate / "run_manifest.json", "Registered candidate manifest")
    if source_manifest.get("model_format") != "huggingface_peft" or source_manifest.get("immutable_release") is not False:
        raise ValueError("Only registered, unpublished Hugging Face PEFT candidates can be published.")

    source_adapter = candidate / "adapter"
    source_tokenizer = candidate / "tokenizer"
    for folder in (source_adapter, source_tokenizer):
        if not folder.is_dir() or any(item.is_symlink() for item in folder.rglob("*")):
            raise ValueError("Candidate adapter/tokenizer folders are missing or contain symlinks.")
    if not (source_adapter / "adapter_config.json").is_file() or not (source_adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Candidate PEFT adapter files are incomplete.")
    if not (source_tokenizer / "tokenizer_config.json").is_file():
        raise ValueError("Candidate tokenizer files are incomplete.")

    release_id = f"published_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    release_dir = (runs_root / release_id).resolve()
    temp_dir = (runs_root / f".tmp_{release_id}").resolve()
    temp_dir.mkdir(parents=False, exist_ok=False)
    try:
        shutil.copytree(source_adapter, temp_dir / "adapter")
        shutil.copytree(source_tokenizer, temp_dir / "tokenizer")
        artifact_hashes: dict[str, str] = {}
        for folder_name in ("adapter", "tokenizer"):
            for item in sorted((temp_dir / folder_name).rglob("*")):
                if item.is_file():
                    artifact_hashes[item.relative_to(temp_dir).as_posix()] = _sha256(item)
        final_adapter = release_dir / "adapter"
        final_tokenizer = release_dir / "tokenizer"
        release_manifest = {
            **candidate_manifest,
            "status": "published",
            "candidate_status": candidate_manifest.get("status"),
            "run_id": release_id,
            "release_id": release_id,
            "model_name": version["model_name"],
            "model_format": "huggingface_peft",
            "base_model": candidate_manifest["base_model"],
            "adapter_path": str(final_adapter),
            "checkpoint_path": str(final_adapter / "adapter_config.json"),
            "tokenizer_path": str(final_tokenizer),
            "source_candidate": str(candidate),
            "source_candidate_manifest_sha256": candidate_hash,
            "candidate_manifest_sha256": candidate_hash,
            "evaluation_report_id": report["id"],
            "evaluation_score": report["overall_score"],
            "artifact_sha256": artifact_hashes,
            "license_review": review,
            "published_by": user_id,
            "published_at": datetime.now(timezone.utc).isoformat(),
            "immutable_release": True,
        }
        (temp_dir / "run_manifest.json").write_text(
            json.dumps(release_manifest, indent=2), encoding="utf-8"
        )
        temp_dir.rename(release_dir)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    release_checkpoint = release_dir / "adapter" / "adapter_config.json"
    release_tokenizer = release_dir / "tokenizer"
    store.upsert_model_version({
        "model_name": version["model_name"],
        "checkpoint_path": str(release_checkpoint),
        "tokenizer_path": str(release_tokenizer),
        "train_type": "qlora",
        "step": 0,
        "train_loss": report.get("eval_loss"),
        "eval_score": report["overall_score"],
        "eval_report_id": report["id"],
        "status": "candidate",
    })
    promoted = store.promote_model_version(str(release_checkpoint))
    store.log_audit(user_id, "model:promote_peft", str(release_checkpoint), "ok", {
        "source_candidate": str(candidate),
        "release_id": release_id,
        "evaluation_report_id": report["id"],
        "artifact_files": len(artifact_hashes),
    })
    return {
        "promoted": promoted,
        "evaluation": report,
        "release": {
            "id": release_id,
            "checkpoint_path": str(release_checkpoint),
            "tokenizer_path": str(release_tokenizer),
            "source_candidate": str(candidate),
            "immutable": True,
        },
    }
