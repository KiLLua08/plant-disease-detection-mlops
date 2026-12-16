"""Shared test constants and helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = ["Apple___healthy", "Tomato___Late_blight", "Potato___Early_blight"]


def write_image(path: Path, seed: int, size: int = 64) -> None:
    """Write a deterministic random RGB PNG."""
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG")
