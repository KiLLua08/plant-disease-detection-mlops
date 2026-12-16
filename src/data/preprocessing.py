"""Dataset discovery, validation and reproducible stratified splitting.

This module is deliberately torch-free: it only needs Pillow and NumPy. The
same preprocessing entry point (:func:`prepare_image_array`) is reused by the
API so inference sees exactly the tensors that training saw.

Layout expected (PlantVillage as distributed on Kaggle)::

    data/raw/PlantVillage/<class_name>/*.JPG
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError
from src.utils.config import PROJECT_ROOT, resolve_path
from src.utils.io import save_json

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class DatasetError(RuntimeError):
    """Raised when the dataset is missing, empty or badly structured."""


@dataclass
class DatasetReport:
    """Result of a dataset inspection."""

    root: str
    num_images: int
    num_classes: int
    class_counts: dict[str, int] = field(default_factory=dict)
    corrupted: list[str] = field(default_factory=list)
    duplicates: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_image_file(path: Path) -> bool:
    """Return True if ``path`` has an image extension."""
    return path.suffix.lower() in IMAGE_EXTENSIONS


def find_dataset_root(base: str | Path) -> Path:
    """Locate the folder whose direct children are class folders.

    Handles the common extra nesting level (``PlantVillage/PlantVillage``,
    ``data/raw/plantvillage dataset/color``) by descending while there is
    exactly one child directory and no images at the current level.

    Raises:
        DatasetError: If ``base`` does not exist.
    """
    current = resolve_path(base)
    if not current.is_dir():
        raise DatasetError(f"Dataset directory not found: {current}")

    for _ in range(3):
        children = [child for child in current.iterdir() if child.is_dir()]
        has_images = any(child.is_file() and is_image_file(child) for child in current.iterdir())
        if has_images or len(children) != 1:
            break
        only_child = children[0]
        # Stop when the single child directly holds images: then `current` is
        # already the class-folder root (a single-class dataset).
        if any(sub.is_file() and is_image_file(sub) for sub in only_child.iterdir()):
            break
        current = only_child
    return current


def discover_class_files(root: str | Path) -> dict[str, list[Path]]:
    """Return ``{class_name: [image paths]}`` for a class-folder dataset.

    Raises:
        DatasetError: If the directory contains no class folders with images.
    """
    base = Path(root)
    mapping: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(p for p in class_dir.iterdir() if p.is_file() and is_image_file(p))
        if files:
            mapping[class_dir.name] = files
    if not mapping:
        raise DatasetError(
            f"No class folders with images found under {base}. "
            "Expected <root>/<class_name>/*.JPG (PlantVillage layout)."
        )
    return mapping


def validate_image(path: str | Path) -> bool:
    """Return True when Pillow can decode the image completely."""
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.convert("RGB")
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def file_digest(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the MD5 hex digest of a file (used for cheap duplicate checks)."""
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset(
    root: str | Path,
    validate: bool = True,
    check_duplicates: bool = False,
    max_duplicate_files: int = 4000,
) -> DatasetReport:
    """Inspect a PlantVillage-style folder: classes, counts, bad images.

    Args:
        root: Class-folder root (see :func:`find_dataset_root`).
        validate: If True, decode every image and list the corrupted ones.
        check_duplicates: If True, hash up to ``max_duplicate_files`` images and
            count repeated contents (exact duplicates only).
    """
    mapping = discover_class_files(root)
    corrupted: list[str] = []
    counts: dict[str, int] = {}

    for class_name, files in mapping.items():
        counts[class_name] = len(files)
        if validate:
            for file_path in files:
                if not validate_image(file_path):
                    corrupted.append(str(file_path))

    duplicates = 0
    if check_duplicates:
        seen: set[str] = set()
        examined = 0
        for files in mapping.values():
            for file_path in files:
                if examined >= max_duplicate_files:
                    break
                digest = file_digest(file_path)
                if digest in seen:
                    duplicates += 1
                seen.add(digest)
                examined += 1

    report = DatasetReport(
        root=str(Path(root)),
        num_images=sum(counts.values()),
        num_classes=len(counts),
        class_counts=counts,
        corrupted=corrupted,
        duplicates=duplicates,
    )
    logger.info(
        "Dataset: %d images, %d classes, %d corrupted, %d duplicate(s)",
        report.num_images,
        report.num_classes,
        len(report.corrupted),
        report.duplicates,
    )
    return report


def stratified_split(
    mapping: Mapping[str, Sequence[Path]],
    train: float = 0.70,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Split each class independently so every split keeps the class balance.

    The shuffle order is derived from ``seed`` and the class name, so the split
    is reproducible and independent of file-system ordering.

    Raises:
        ValueError: If the fractions are negative or do not sum to 1.
    """
    if train <= 0 or val < 0 or test < 0 or abs(train + val + test - 1.0) > 1e-6:
        raise ValueError("Split fractions must be non-negative and sum to 1.0")
    if not mapping:
        raise DatasetError("Cannot split an empty dataset")

    splits: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for class_name, files in sorted(mapping.items()):
        items = sorted(files)
        rng = random.Random(f"{seed}:{class_name}")
        rng.shuffle(items)
        count = len(items)
        n_train = max(1, int(count * train)) if count > 2 else max(1, count - 2)
        n_val = int(count * val) if count - n_train > 1 else 0
        n_val = min(n_val, max(0, count - n_train - 1))
        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train : n_train + n_val])
        splits["test"].extend(items[n_train + n_val :])

    return splits


def create_split_manifest(data_config: Mapping[str, Any], validate: bool = True) -> dict[str, Any]:
    """Build the train/val/test manifest described by ``configs/data.yaml``.

    Returns a dictionary with relative file paths (relative to the repository
    root) so the manifest stays valid if the project folder is moved.
    """
    dataset = data_config["dataset"]
    root = find_dataset_root(dataset["raw_dir"])
    mapping = discover_class_files(root)

    if validate:
        kept: dict[str, list[Path]] = {}
        dropped: list[str] = []
        for class_name, files in mapping.items():
            good = [file for file in files if validate_image(file)]
            dropped.extend(str(file) for file in files if file not in set(good))
            if good:
                kept[class_name] = good
        mapping = kept
    else:
        dropped = []

    split_cfg = dataset["split"]
    splits = stratified_split(
        mapping,
        train=split_cfg["train"],
        val=split_cfg["val"],
        test=split_cfg["test"],
        seed=split_cfg["seed"],
    )

    def relative(paths: Iterable[Path]) -> list[str]:
        result: list[str] = []
        for path in paths:
            resolved = Path(path).resolve()
            try:
                result.append(str(resolved.relative_to(PROJECT_ROOT)))
            except ValueError:  # dataset outside the repository (tests, custom paths)
                result.append(str(resolved))
        return result

    class_names = sorted(mapping)
    try:
        root_display = str(root.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        root_display = str(root.resolve())

    manifest = {
        "dataset": dataset["name"],
        "root": root_display,
        "seed": split_cfg["seed"],
        "fractions": {
            "train": split_cfg["train"],
            "val": split_cfg["val"],
            "test": split_cfg["test"],
        },
        "num_classes": len(class_names),
        "class_names": class_names,
        "counts": {name: len(splits[name]) for name in splits},
        "class_counts": {name: len(files) for name, files in sorted(mapping.items())},
        "corrupted_images": dropped,
        "splits": {name: relative(paths) for name, paths in splits.items()},
    }
    return manifest


def write_processed_dataset(
    data_config: Mapping[str, Any], validate: bool = True
) -> dict[str, Any]:
    """Create the split manifest under ``processed_dir`` and return it."""
    dataset = data_config["dataset"]
    processed_dir = resolve_path(dataset["processed_dir"])
    manifest = create_split_manifest(data_config, validate=validate)
    save_json(manifest, processed_dir / "splits.json")
    save_json(manifest["class_names"], processed_dir / "class_names.json")
    logger.info("Wrote %s and class_names.json to %s", "splits.json", processed_dir)
    return manifest


def prepare_image_array(
    image: Image.Image,
    image_size: int = 224,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> np.ndarray:
    """Resize, convert and normalise a PIL image to a ``(1, 3, H, W)`` array.

    This is the single shared inference preprocessing used by the API and by
    the ONNX parity check, so it must stay free of augmentation.
    """
    mean_arr = np.asarray(mean if mean is not None else [0.485, 0.456, 0.406], dtype=np.float32)
    std_arr = np.asarray(std if std is not None else [0.229, 0.224, 0.225], dtype=np.float32)

    rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    array = (array - mean_arr) / std_arr
    return np.transpose(array, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def load_image_from_bytes(payload: bytes) -> Image.Image:
    """Decode an uploaded image.

    Raises:
        DatasetError: If the bytes are not a valid image.
    """
    from io import BytesIO

    try:
        image = Image.open(BytesIO(payload))
        image.load()
        return image.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise DatasetError(f"Uploaded file is not a valid image: {exc}") from exc
