"""Live hardware detection and honest training feasibility checks for CPU and GPU nodes."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from nova_core.config.schema import ModelConfig, TrainConfig
from nova_core.hardware.estimator import count_parameters, estimate_training_resources


def _read_meminfo_gb() -> tuple[float, float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return 4.0, 2.0
    total_kb = 0
    avail_kb = 0
    for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("MemTotal:"):
            total_kb = int(line.split()[1])
        elif line.startswith("MemAvailable:"):
            avail_kb = int(line.split()[1])
    return round(total_kb / (1024 ** 2), 2), round(avail_kb / (1024 ** 2), 2)


def _probe_nvidia_smi() -> dict[str, Any] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            shell=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 4:
            return {
                "gpu_name": parts[0],
                "gpu_vram_total_gb": round(float(parts[1]) / 1024.0, 2),
                "gpu_vram_used_gb": round(float(parts[2]) / 1024.0, 2),
                "gpu_utilization_pct": float(parts[3]),
            }
    except Exception:
        return None
    return None


def probe_hardware(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Detect real CPU, RAM, Disk, PyTorch, CUDA/MPS, and GPU memory state."""
    root = Path(repo_root or ".").resolve()
    disk = shutil.disk_usage(root)
    ram_total_gb, ram_avail_gb = _read_meminfo_gb()

    torch_installed = False
    cuda_available = False
    mps_available = False
    gpu_name = ""
    gpu_vram_total_gb = 0.0
    gpu_vram_used_gb = 0.0
    gpu_utilization_pct = 0.0

    try:
        import torch

        torch_installed = True
        cuda_available = bool(torch.cuda.is_available())
        mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            gpu_vram_total_gb = round(props.total_memory / (1024 ** 3), 2)
            gpu_vram_used_gb = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
    except ImportError:
        pass

    smi = _probe_nvidia_smi()
    if smi:
        gpu_name = smi["gpu_name"] or gpu_name
        gpu_vram_total_gb = smi["gpu_vram_total_gb"] or gpu_vram_total_gb
        gpu_vram_used_gb = smi["gpu_vram_used_gb"]
        gpu_utilization_pct = smi["gpu_utilization_pct"]

    if cuda_available and gpu_vram_total_gb >= 12.0:
        tier = "gpu_capable"
        recommended_models = ["nova-nano-gpu", "nova-100m-base", "nova-omni-curriculum"]
    elif cuda_available or mps_available:
        tier = "entry_gpu"
        recommended_models = ["nova-mini-curriculum", "nova-omni-curriculum", "nova-nano-gpu"]
    else:
        tier = "cpu_research"
        recommended_models = ["nova-pico-local", "nova-mini-curriculum", "nova-omni-curriculum"]

    return {
        "cpu_cores": os.cpu_count() or 1,
        "ram_total_gb": ram_total_gb,
        "ram_avail_gb": ram_avail_gb,
        "disk_free_gb": round(disk.free / (1024 ** 3), 2),
        "torch_installed": torch_installed,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "gpu_name": gpu_name or "None (CPU-only runtime)",
        "gpu_vram_total_gb": gpu_vram_total_gb,
        "gpu_vram_used_gb": gpu_vram_used_gb,
        "gpu_utilization_pct": gpu_utilization_pct,
        "hardware_tier": tier,
        "recommended_models": recommended_models,
        "active_backend": "torch" if torch_installed else "pure_python_cpu",
    }


def assess_training_feasibility(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    hw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether requested model + batch fits available CPU/RAM/VRAM without silent fakes."""
    info = hw or probe_hardware()
    params = count_parameters(model_cfg)
    est = estimate_training_resources(model_cfg, train_cfg)

    warnings: list[str] = []
    feasible = True
    recommended = None

    if not info["torch_installed"] and params.total_params > 500_000:
        feasible = False
        warnings.append(
            f"Requested model '{model_cfg.model_name}' has {params.total_params:,} parameters, which exceeds "
            "pure-Python CPU training speed limits without PyTorch/CUDA."
        )
        recommended = {
            "model_name": "nova-omni-curriculum",
            "max_steps": min(train_cfg.max_steps, 40),
            "seq_len": min(train_cfg.seq_len, 48),
            "micro_batch_size": 2,
            "reason": "Fits 2-vCPU pure-Python analytical autograd cleanly; export to PyTorch GPU for >=10M param models.",
        }
    elif info["cuda_available"] and est.total_training_vram_gib > max(0.5, info["gpu_vram_total_gb"] * 0.9):
        feasible = False
        warnings.append(
            f"Estimated training VRAM ({est.total_training_vram_gib:.2f} GiB) exceeds available GPU VRAM ({info['gpu_vram_total_gb']:.2f} GiB)."
        )
        recommended = {
            "micro_batch_size": 1,
            "grad_accum_steps": max(2, train_cfg.grad_accum_steps * 2),
            "activation_checkpointing": True,
            "mixed_precision": "bf16",
        }

    if not info["cuda_available"] and not info.get("mps_available", False):
        available_ram = float(info.get("ram_avail_gb", 0.0))
        safe_ram_budget = max(0.5, available_ram * 0.70)
        if est.total_training_vram_gib > safe_ram_budget:
            feasible = False
            warnings.append(
                f"Estimated CPU training memory ({est.total_training_vram_gib:.2f} GiB) "
                f"exceeds the safe budget ({safe_ram_budget:.2f} GiB) based on "
                f"{available_ram:.2f} GiB currently available RAM."
            )
            recommended = {
                "micro_batch_size": 1,
                "grad_accum_steps": max(2, train_cfg.grad_accum_steps * 2),
                "activation_checkpointing": True,
                "mixed_precision": "fp32",
                "reason": "Reduce model width/layers and sequence length or move training to a larger host.",
            }

    return {
        "feasible": feasible,
        "total_params": params.total_params,
        "estimated_vram_gib": est.total_training_vram_gib,
        "recommended_gpu_tier": est.recommended_gpu_tier,
        "warnings": warnings,
        "recommended_override": recommended,
        "hardware": info,
    }
