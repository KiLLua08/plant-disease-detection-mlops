"""Fixtures shared by the ML tests and the API tests.

The dataset and the checkpoint are synthetic: a random CNN and random images.
Tests therefore check contracts and shapes, never model quality.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.helpers import CLASS_NAMES, write_image


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Three classes with 10 images each, plus one corrupted file."""
    root = tmp_path_factory.mktemp("plantvillage") / "PlantVillage"
    seed = 0
    for class_name in CLASS_NAMES:
        for index in range(10):
            write_image(root / class_name / f"{class_name}_{index}.png", seed)
            seed += 1
    (root / CLASS_NAMES[0] / "broken.png").write_bytes(b"not an image")
    return root


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A randomly initialised BaselineCNN checkpoint for three classes."""
    import torch
    from src.models.cnn import BaselineCNN

    torch.manual_seed(0)
    model = BaselineCNN(num_classes=len(CLASS_NAMES), dropout=0.0)
    path = tmp_path_factory.mktemp("checkpoints") / "baseline_cnn_best.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "architecture": "baseline_cnn",
            "num_classes": len(CLASS_NAMES),
            "class_names": CLASS_NAMES,
            "image_size": 64,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "epoch": 0,
            "history": [],
        },
        path,
    )
    return path
