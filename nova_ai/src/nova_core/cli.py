"""Command-line interface for NOVA AI Phase 1 diagnostics and resource estimation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from nova_core.config.schema import load_model_config, load_train_config
from nova_core.hardware.estimator import count_parameters, estimate_training_resources
from nova_core.runtime.diagnostics import collect_system_report, verify_phase1_environment


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nova",
        description="NOVA AI Phase 1 Environment, Config & Hardware Estimator CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    doctor_cmd = sub.add_parser("doctor", help="Inspect Python, RAM, and accelerator status")
    doctor_cmd.add_argument("--json", action="store_true", help="Emit JSON output")

    verify_cmd = sub.add_parser("verify", help="Verify Phase 1 repository and invariants")
    verify_cmd.add_argument("--repo-root", default=str(_default_repo_root()))
    verify_cmd.add_argument("--json", action="store_true", help="Emit JSON output")

    est_cmd = sub.add_parser("estimate", help="Estimate parameter count, VRAM, and FLOPs")
    est_cmd.add_argument("--config", required=True, help="Path to ModelConfig JSON/YAML")
    est_cmd.add_argument("--train-config", required=True, help="Path to TrainConfig JSON/YAML")
    est_cmd.add_argument("--json", action="store_true", help="Emit JSON output")

    args = parser.parse_args(argv)

    if args.command == "doctor":
        report = collect_system_report()
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(f"NOVA AI System Doctor")
            print(f"  Python      : {report.python_version}")
            print(f"  OS / Arch   : {report.platform_system} / {report.platform_machine}")
            print(f"  CPU Cores   : {report.cpu_cores}")
            print(f"  System RAM  : {report.ram_total_gib} GiB")
            print(f"  PyTorch     : {report.torch_version or 'not installed (pip install -r requirements.txt)'}")
            print(f"  CUDA GPUs   : {report.cuda_device_count} ({report.cuda_devices})")
            print(f"  Apple MPS   : {report.mps_available}")
            print(f"  Best Device : {report.recommended_device}")
        return 0

    if args.command == "verify":
        result = verify_phase1_environment(args.repo_root)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print("NOVA AI Phase 1 Verification")
            for chk in result["checks"]:
                mark = "PASS" if chk["passed"] else "FAIL"
                print(f"  [{mark}] {chk['name']}: {chk['detail']}")
            print(f"Overall: {'PASSED' if result['passed'] else 'FAILED'}")
        return 0 if result["passed"] else 1

    if args.command == "estimate":
        model_cfg = load_model_config(args.config)
        train_cfg = load_train_config(args.train_config)
        breakdown = count_parameters(model_cfg)
        est = estimate_training_resources(model_cfg, train_cfg)
        payload = {"parameters": breakdown.to_dict(), "estimate": est.to_dict()}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"NOVA AI Hardware Estimate — {est.model_name}")
            print(f"  Total Parameters      : {est.total_params:,}")
            print(f"  Non-Embedding Params  : {est.non_embedding_params:,}")
            print(f"  Weights / Gradients   : {est.weights_gib:.3f} GiB / {est.gradients_gib:.3f} GiB")
            print(f"  Optimizer (AdamW)     : {est.optimizer_states_gib:.3f} GiB")
            print(f"  Activations           : {est.activations_gib:.3f} GiB")
            print(f"  Total Training VRAM   : {est.total_training_vram_gib:.3f} GiB")
            print(f"  KV Cache / Seq        : {est.kv_cache_per_seq_mib:.2f} MiB")
            print(f"  FLOPs / Step          : {est.flops_per_step:.3e}")
            print(f"  Chinchilla Tokens     : {est.chinchilla_optimal_tokens:,}")
            print(f"  Recommended Hardware  : {est.recommended_gpu_tier}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
