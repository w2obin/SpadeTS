"""Random-seed helpers for reproducible evaluation."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def fix_random_seed(seed: int | None = 2021) -> None:
    """Seed Python, NumPy, and PyTorch without changing backend flags."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fix_all_random_seed(seed: int | None = 2021) -> None:
    """Seed all RNGs and request deterministic cuDNN behavior."""
    if seed is None:
        return
    os.environ["PYTHONHASHSEED"] = str(seed)
    fix_random_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.enabled = False
