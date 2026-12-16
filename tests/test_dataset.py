"""Tests for the torchvision transforms and Dataset wrapper."""

from __future__ import annotations

import pytest
import torch
from src.data.dataset import ManifestDataset, build_transforms, datasets_from_manifest

from tests.helpers import CLASS_NAMES


def test_train_transform_output_shape_and_type(tiny_dataset) -> None:
    from PIL import Image

    transform = build_transforms(image_size=64, train=True)
    tensor = transform(Image.open(next(tiny_dataset.glob("*/*.png"))))
    assert torch.is_tensor(tensor)
    assert tuple(tensor.shape) == (3, 64, 64)


def test_eval_transform_is_deterministic(tiny_dataset) -> None:
    from PIL import Image

    transform = build_transforms(image_size=64, train=False)
    image = Image.open(next(tiny_dataset.glob("*/*.png")))
    assert torch.equal(transform(image), transform(image))


def test_manifest_dataset_returns_image_and_label(tiny_dataset) -> None:
    paths = sorted(tiny_dataset.glob("Tomato___Late_blight/*.png"))[:3]
    dataset = ManifestDataset(paths, [1, 1, 1], build_transforms(64, train=False))
    assert len(dataset) == 3
    image, label = dataset[0]
    assert label == 1
    assert tuple(image.shape) == (3, 64, 64)


def test_manifest_dataset_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        ManifestDataset(["a.png", "b.png"], [0])


def test_datasets_from_manifest_maps_labels_to_class_names(tiny_dataset) -> None:
    manifest = {
        "class_names": list(CLASS_NAMES),
        "splits": {
            "train": [str(tiny_dataset / CLASS_NAMES[2] / "Potato___Early_blight_0.png")],
            "val": [],
            "test": [str(tiny_dataset / CLASS_NAMES[1] / "Tomato___Late_blight_0.png")],
        },
    }
    datasets = datasets_from_manifest(manifest, image_size=32)
    _, label = datasets["train"][0]
    assert label == 2
    _, test_label = datasets["test"][0]
    assert test_label == 1
    assert len(datasets["val"]) == 0
