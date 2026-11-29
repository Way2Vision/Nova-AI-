"""System environment, accelerator probing, and Phase 1 verification checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import platform
import sys
from typing import Any

from nova_core.config.schema import load_model_config, load_train_config
from nova_core.hardware.estimator import estimate_training_resources
from nova_core.runtime.seeding import seed_everything


@dataclass(frozen=True, slots=True)
class SystemReport:
    """Snapshot of the local Python, OS, RAM, and PyTorch accelerator environment."""

    python_version: str
    platform_system: str
    platform_machine: str
    cpu_cores: int
    ram_total_gib: float | None
    torch_installed: bool
    torch_version: str | None
    cuda_available: bool
    cuda_device_count: int
    cuda_devices: list[str]
    mps_available: bool
    recommended_device: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_ram_gib() -> float | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return round((kb * 1024) / (1024 ** 3), 2)
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024 ** 3), 2)
    return None


def collect_system_report() -> SystemReport:
    """Probe Python runtime, CPU/RAM, and optional PyTorch accelerators."""
    torch_installed = False
    torch_version: str | None = None
    cuda_available = False
    cuda_count = 0
    cuda_devices: list[str] = []
    mps_available = False

    try:
        import torch  # type: ignore[import-not-found]

        torch_installed = True
        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_count = int(torch.cuda.device_count())
            cuda_devices = [torch.cuda.get_device_name(i) for i in range(cuda_count)]
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_available = bool(mps_backend and mps_backend.is_available())
    except ImportError:
        pass

    if cuda_available:
        recommended_device = "cuda"
    elif mps_available:
        recommended_device = "mps"
    else:
        recommended_device = "cpu"

    return SystemReport(
        python_version=platform.python_version(),
        platform_system=platform.system(),
        platform_machine=platform.machine(),
        cpu_cores=os.cpu_count() or 1,
        ram_total_gib=_detect_ram_gib(),
        torch_installed=torch_installed,
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_device_count=cuda_count,
        cuda_devices=cuda_devices,
        mps_available=mps_available,
        recommended_device=recommended_device,
    )


def verify_phase1_environment(repo_root: str | Path) -> dict[str, Any]:
    """Run all Phase 1 structural, config, determinism, and estimator checks."""
    root = Path(repo_root).resolve()
    checks: list[dict[str, Any]] = []

    py_ok = sys.version_info >= (3, 11)
    checks.append({
        "name": "python_version >= 3.11",
        "passed": py_ok,
        "detail": platform.python_version(),
    })

    required_files = [
        "pyproject.toml",
        "requirements.txt",
        ".env.example",
        "configs/model/nova_nano_15m.json",
        "configs/model/nova_micro_125m.json",
        "configs/model/nova_small_350m.json",
        "configs/model/nova_base_1b.json",
        "configs/train/local_cpu_debug.json",
        "configs/train/single_gpu_pretrain.json",
    ]
    missing = [rel for rel in required_files if not (root / rel).exists()]
    checks.append({
        "name": "repository_layout",
        "passed": len(missing) == 0,
        "detail": "All Phase 1 files present" if not missing else f"Missing: {missing}",
    })

    seed_status = seed_everything(42)
    checks.append({
        "name": "deterministic_seeding",
        "passed": seed_status["python_random"],
        "detail": f"seed=42 active ({seed_status})",
    })

    model_nano = load_model_config(root / "configs/model/nova_nano_15m.json")
    train_cpu = load_train_config(root / "configs/train/local_cpu_debug.json")
    est_nano = estimate_training_resources(model_nano, train_cpu)
    checks.append({
        "name": "nova_nano_15m_validation_and_estimate",
        "passed": est_nano.total_params > 15_000_000 and est_nano.total_training_vram_gib > 0,
        "detail": (
            f"{est_nano.total_params:,} params, "
            f"{est_nano.total_training_vram_gib:.3f} GiB training RAM"
        ),
    })

    model_micro = load_model_config(root / "configs/model/nova_micro_125m.json")
    train_gpu = load_train_config(root / "configs/train/single_gpu_pretrain.json")
    est_micro = estimate_training_resources(model_micro, train_gpu)
    checks.append({
        "name": "nova_micro_125m_validation_and_estimate",
        "passed": est_micro.total_params > 120_000_000 and est_micro.total_training_vram_gib > 0,
        "detail": (
            f"{est_micro.total_params:,} params, "
            f"{est_micro.total_training_vram_gib:.3f} GiB training VRAM"
        ),
    })

    system_report = collect_system_report()
    all_passed = all(item["passed"] for item in checks)
    return {
        "phase": 1,
        "passed": all_passed,
        "system": system_report.to_dict(),
        "checks": checks,
        "presets": [est_nano.to_dict(), est_micro.to_dict()],
    }
