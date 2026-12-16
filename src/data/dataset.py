"""PyTorch Dataset and DataLoader construction.

Training uses random augmentation; validation and test use deterministic
resize + centre crop only. Both normalise with the ImageNet statistics from
``configs/data.yaml`` because the pretrained backbone expects them.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from src.utils.config import PROJECT_ROOT, resolve_path
from src.utils.io import load_json
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)


class ManifestDataset(Dataset):
    """Image dataset backed by a list of paths and integer labels."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        labels: Sequence[int],
        transform: Any | None = None,
    ) -> None:
        if len(paths) != len(labels):
            raise ValueError("paths and labels must have the same length")
        self.paths = [Path(path) for path in paths]
        self.labels = [int(label) for label in labels]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        image = Image.open(self.paths[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def build_transforms(
    image_size: int = 224,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    train: bool = False,
) -> Any:
    """Return the torchvision transform pipeline for training or evaluation."""
    mean = list(mean) if mean is not None else [0.485, 0.456, 0.406]
    std = list(std) if std is not None else [0.229, 0.224, 0.225]

    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    resize = int(round(image_size * 1.14))
    return transforms.Compose(
        [
            transforms.Resize((resize, resize)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_manifest(processed_dir: str | Path = "data/processed") -> dict[str, Any]:
    """Load ``splits.json`` written by :mod:`src.data.preprocessing`.

    Raises:
        FileNotFoundError: If the manifest is missing (dataset not prepared).
    """
    path = resolve_path(processed_dir) / "splits.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {path}. Run `python scripts/preprocess_data.py` first."
        )
    return load_json(path)


def datasets_from_manifest(
    manifest: Mapping[str, Any], image_size: int = 224, mean=None, std=None
) -> dict[str, ManifestDataset]:
    """Build train/val/test datasets from a split manifest."""
    class_names = list(manifest["class_names"])
    class_to_index = {name: index for index, name in enumerate(class_names)}

    def absolute(relative_paths: Sequence[str]) -> list[Path]:
        return [PROJECT_ROOT / relative for relative in relative_paths]

    datasets: dict[str, ManifestDataset] = {}
    for split in ("train", "val", "test"):
        relative_paths = manifest["splits"].get(split, [])
        paths = absolute(relative_paths)
        labels = [class_to_index[path.parent.name] for path in paths]
        transform = build_transforms(
            image_size=image_size, mean=mean, std=std, train=(split == "train")
        )
        datasets[split] = ManifestDataset(paths, labels, transform)
    return datasets


def create_dataloaders(
    data_config: Mapping[str, Any],
    training_config: Mapping[str, Any],
    splits: Sequence[str] = ("train", "val", "test"),
) -> tuple[dict[str, DataLoader], list[str], dict[str, Any]]:
    """Create DataLoaders for the requested splits.

    Returns:
        ``(loaders, class_names, manifest)``.
    """
    dataset_cfg = data_config["dataset"]
    manifest = load_manifest(dataset_cfg["processed_dir"])
    datasets = datasets_from_manifest(
        manifest,
        image_size=dataset_cfg.get("image_size", 224),
        mean=dataset_cfg.get("mean"),
        std=dataset_cfg.get("std"),
    )

    # Each worker is a full process that imports torch (~200 MB). On a 16 GB
    # laptop with a 4 GB GPU, spawning workers for all splits at once can exhaust
    # RAM, so only the training loader is parallel: validation and test splits use
    # their own single process. Workers are capped by the CPU count.
    cpu_count = os.cpu_count() or 1
    configured_workers = max(0, int(training_config.get("num_workers", 0)))
    train_workers = min(configured_workers, max(1, cpu_count - 1))
    pin_memory = torch.cuda.is_available()

    loaders: dict[str, DataLoader] = {}
    for split in splits:
        is_train = split == "train"
        batch_size = (
            int(training_config.get("batch_size", 16))
            if is_train
            else int(training_config.get("eval_batch_size", 32))
        )
        loaders[split] = DataLoader(
            datasets[split],
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=train_workers if is_train else 0,
            pin_memory=pin_memory,
            drop_last=False,
        )
    return loaders, list(manifest["class_names"]), manifest


def class_distribution(manifest: Mapping[str, Any]) -> dict[str, int]:
    """Return the number of images in each split."""
    return {split: len(paths) for split, paths in manifest["splits"].items()}


def tensor_from_array(array: np.ndarray) -> torch.Tensor:
    """Convert a ``(1, 3, H, W)`` preprocessed NumPy array to a torch tensor."""
    return torch.from_numpy(np.ascontiguousarray(array)).float()
