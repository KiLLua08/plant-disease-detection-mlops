"""Small JSON helpers shared by the pipeline scripts and the backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_json(data: Any, path: str | Path) -> Path:
    """Write ``data`` as indented JSON, creating parent folders as needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    return file_path


def load_json(path: str | Path) -> Any:
    """Read a JSON file.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
