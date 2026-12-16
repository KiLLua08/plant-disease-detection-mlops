"""Tests for dataset discovery, validation and stratified splitting."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from src.data.preprocessing import (
    DatasetError,
    create_split_manifest,
    discover_class_files,
    find_dataset_root,
    inspect_dataset,
    prepare_image_array,
    stratified_split,
    validate_image,
    write_processed_dataset,
)

from tests.helpers import CLASS_NAMES


def test_discover_class_files_finds_all_classes(tiny_dataset) -> None:
    mapping = discover_class_files(tiny_dataset)
    assert sorted(mapping) == sorted(CLASS_NAMES)
    for files in mapping.values():
        assert len(files) >= 10


def test_validate_image_rejects_corrupted_file(tiny_dataset) -> None:
    assert validate_image(tiny_dataset / CLASS_NAMES[0] / f"{CLASS_NAMES[0]}_0.png")
    assert not validate_image(tiny_dataset / CLASS_NAMES[0] / "broken.png")


def test_inspect_dataset_reports_counts_and_corruption(tiny_dataset) -> None:
    report = inspect_dataset(tiny_dataset)
    assert report.num_classes == 3
    assert report.num_images >= 30
    assert any("broken.png" in path for path in report.corrupted)


def test_find_dataset_root_descends_into_single_wrapper(tmp_path) -> None:
    nested = tmp_path / "outer" / "inner"
    (nested / "ClassA").mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(nested / "ClassA" / "a.png")
    assert find_dataset_root(tmp_path / "outer") == nested


def test_find_dataset_root_missing_directory_raises(tmp_path) -> None:
    with pytest.raises(DatasetError, match="not found"):
        find_dataset_root(tmp_path / "missing")


def test_stratified_split_is_reproducible_and_complete(tiny_dataset) -> None:
    mapping = discover_class_files(tiny_dataset)
    first = stratified_split(mapping, 0.7, 0.15, 0.15, seed=42)
    second = stratified_split(mapping, 0.7, 0.15, 0.15, seed=42)
    assert first == second

    every = [path for split in first.values() for path in split]
    assert len(every) == len(set(every)), "an image must appear in exactly one split"
    total = sum(len(mapping[name]) for name in mapping)
    assert len(every) == total


def test_stratified_split_keeps_each_class_in_train(tiny_dataset) -> None:
    mapping = discover_class_files(tiny_dataset)
    splits = stratified_split(mapping, 0.7, 0.15, 0.15, seed=7)
    train_classes = {path.parent.name for path in splits["train"]}
    assert train_classes == set(mapping)


def test_split_fractions_are_enforced(tiny_dataset) -> None:
    mapping = discover_class_files(tiny_dataset)
    splits = stratified_split(mapping, 0.7, 0.15, 0.15, seed=42)
    total = sum(len(split) for split in splits.values())
    assert 0.6 <= len(splits["train"]) / total <= 0.8
    assert len(splits["val"]) > 0 and len(splits["test"]) > 0


def test_invalid_split_fractions_raise(tiny_dataset) -> None:
    mapping = discover_class_files(tiny_dataset)
    with pytest.raises(ValueError, match="sum to 1.0"):
        stratified_split(mapping, 0.5, 0.5, 0.5, seed=1)


def test_write_processed_dataset_writes_manifest(tiny_dataset, tmp_path) -> None:
    config = {
        "dataset": {
            "name": "PlantVillage",
            "raw_dir": str(tiny_dataset),
            "processed_dir": str(tmp_path / "processed"),
            "split": {"train": 0.7, "val": 0.15, "test": 0.15, "seed": 42},
        }
    }
    manifest = write_processed_dataset(config)
    assert manifest["num_classes"] == 3
    assert manifest["class_names"] == sorted(CLASS_NAMES)
    assert (tmp_path / "processed" / "splits.json").is_file()
    assert (tmp_path / "processed" / "class_names.json").is_file()
    assert not any("broken" in path for path in manifest["splits"]["train"])


def test_create_split_manifest_drops_corrupted_images(tiny_dataset) -> None:
    config = {
        "dataset": {
            "name": "PlantVillage",
            "raw_dir": str(tiny_dataset),
            "processed_dir": "unused",
            "split": {"train": 0.7, "val": 0.15, "test": 0.15, "seed": 1},
        }
    }
    manifest = create_split_manifest(config, validate=True)
    assert any("broken.png" in path for path in manifest["corrupted_images"])
    assert sum(len(paths) for paths in manifest["splits"].values()) == 30


def test_prepare_image_array_shape_and_normalisation() -> None:
    image = Image.new("RGB", (300, 200), color=(255, 255, 255))
    array = prepare_image_array(image, image_size=64, mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0])
    assert array.shape == (1, 3, 64, 64)
    assert array.dtype == np.float32
    assert np.allclose(array, 1.0)

    normalised = prepare_image_array(
        image, image_size=32, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
    )
    assert np.allclose(normalised, 1.0)
