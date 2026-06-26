"""Shared helpers: paths, seeding, device selection.

Kept tiny so notebooks can `from models.utils import *` without surprises.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
PLOTS_DIR = PROJECT_ROOT / "models" / "plots"

for _d in (DATA_PROCESSED, ARTIFACTS_DIR, PLOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Make experiments reproducible across numpy / random / torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(prefer_gpu: bool = True):
    """Return a torch device. Falls back to CPU when CUDA is unavailable.

    RTX 2060 has 6 GB VRAM — fine for the small recurrent nets we use here.
    """
    import torch

    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
