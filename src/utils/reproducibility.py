"""Utilities for reproducible experiments."""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch so runs are reproducible.

    Args:
        seed: Seed value applied to every RNG.
        deterministic: If True, force deterministic cuDNN kernels. This is
            slower and may raise errors for some ops, so it defaults to False.
    """
    # torch is installed separately from requirements.txt (see README), so it
    # is imported lazily to keep this module importable before torch exists.
    import torch

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
