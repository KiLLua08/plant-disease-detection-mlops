"""Tests for configuration loading and path resolution."""

from __future__ import annotations

import pytest
from src.utils.config import ConfigError, deep_merge, load_config, load_yaml, resolve_path


def test_load_config_returns_yaml_mapping() -> None:
    config = load_config("model")
    assert isinstance(config, dict)
    assert "architecture" in config


def test_missing_config_raises_config_error() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config("does_not_exist")


def test_non_mapping_yaml_raises_config_error(tmp_path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_yaml(path)


def test_deep_merge_overrides_nested_keys_only() -> None:
    base = {"a": 1, "nested": {"x": 1, "y": 2}}
    merged = deep_merge(base, {"nested": {"y": 3}, "b": 4})
    assert merged == {"a": 1, "nested": {"x": 1, "y": 3}, "b": 4}
    assert base["nested"]["y"] == 2, "deep_merge must not mutate the base mapping"


def test_load_config_honours_overrides() -> None:
    config = load_config("training", {"batch_size": 4})
    assert config["batch_size"] == 4
    assert load_config("training")["batch_size"] != 4


def test_resolve_path_makes_relative_paths_absolute() -> None:
    assert resolve_path("data/raw").is_absolute()
    assert str(resolve_path("data/raw")).endswith("data/raw")


def test_configs_are_valid_yaml_with_expected_sections() -> None:
    for name, sections in {
        "data": {"dataset"},
        "model": {"architecture", "num_classes", "export", "gradcam"},
        "training": {"epochs", "batch_size", "optimizer", "scheduler"},
    }.items():
        config = load_config(name)
        assert sections.issubset(config.keys()), (
            f"{name}.yaml is missing {sections - config.keys()}"
        )
