"""Reproducibility helpers for deterministic seeding and environment metadata."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_runtime_metadata() -> dict[str, Any]:
    """Return basic runtime versions and hardware availability for experiment logging."""
    import platform
    import sys

    meta: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch

        meta["torch_version"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
    except ImportError:
        meta["torch_version"] = None
        meta["cuda_available"] = False
    return meta
