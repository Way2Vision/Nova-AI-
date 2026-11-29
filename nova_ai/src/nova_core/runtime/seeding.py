"""Deterministic pseudo-random seeding across Python, NumPy, and PyTorch."""

from __future__ import annotations

import os
import random


def seed_everything(seed: int, deterministic_cuda: bool = False) -> dict[str, bool]:
    """Seed Python stdlib, NumPy, and PyTorch (if installed) for reproducibility."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    status: dict[str, bool] = {
        "python_random": True,
        "numpy": False,
        "torch": False,
        "cuda": False,
    }

    try:
        import numpy as np  # type: ignore[import-not-found]

        np.random.seed(seed)
        status["numpy"] = True
    except ImportError:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        status["torch"] = True
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            status["cuda"] = True
            if deterministic_cuda:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return status
