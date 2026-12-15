"""Sanity checks for the dataset configuration."""

from src.utils.config import load_config


def test_data_config_loads() -> None:
    config = load_config("data")
    assert "dataset" in config


def test_dataset_constants_match_plantvillage() -> None:
    dataset = load_config("data")["dataset"]
    assert dataset["num_classes"] == 38
    assert dataset["expected_num_images"] == 54305
    assert dataset["image_size"] == 224


def test_split_fractions_sum_to_one() -> None:
    split = load_config("data")["dataset"]["split"]
    total = split["train"] + split["val"] + split["test"]
    assert abs(total - 1.0) < 1e-6


def test_dataset_dirs_live_under_data_root() -> None:
    dataset = load_config("data")["dataset"]
    assert dataset["raw_dir"].startswith("data/")
    assert dataset["processed_dir"].startswith("data/")
