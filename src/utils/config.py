"""Configuration loading utilities.

All data, model and training parameters live in ``configs/*.yaml`` so that
experiments are reproducible and can be overridden without editing code.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class ConfigError(ValueError):
    """Raised when a configuration file is missing or malformed."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary.

    Args:
        path: Path to the YAML file. Relative paths are resolved against the
            repository root.

    Raises:
        ConfigError: If the file does not exist or does not contain a mapping.
    """
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = PROJECT_ROOT / file_path
    if not file_path.is_file():
        raise ConfigError(f"Configuration file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Expected a mapping at the top level of {file_path}")
    return data


def load_config(name: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` and optionally merge overrides into it.

    Args:
        name: Config stem, e.g. ``"data"``, ``"model"`` or ``"training"``.
        overrides: Optional nested dictionary merged over the file contents.

    Returns:
        The parsed (and merged) configuration dictionary.
    """
    config = load_yaml(CONFIG_DIR / f"{name}.yaml")
    if overrides:
        config = deep_merge(config, overrides)
    return config


def deep_merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` with ``overrides`` recursively merged in.

    Nested dictionaries are merged key by key; any other value in
    ``overrides`` replaces the corresponding value in ``base``.
    """
    merged: dict[str, Any] = dict(base)
    for key, value in overrides.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def resolve_path(path: str | Path) -> Path:
    """Resolve a project-relative path (as written in YAML) to an absolute path."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
