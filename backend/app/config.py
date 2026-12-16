"""Backend settings read from environment variables.

Defaults match the repository layout, so a local run works after training and
export. In Docker the same defaults apply because the project is copied to
``/app``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from src.utils.config import PROJECT_ROOT


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Runtime configuration for the prediction API."""

    app_name: str = "Plant Disease Detection API"
    version: str = "1.0.0"
    onnx_model_path: str = field(
        default_factory=lambda: os.getenv(
            "ONNX_MODEL_PATH", str(PROJECT_ROOT / "models" / "exported" / "resnet50.onnx")
        )
    )
    checkpoint_path: str = field(
        default_factory=lambda: os.getenv(
            "CHECKPOINT_PATH", str(PROJECT_ROOT / "models" / "checkpoints" / "resnet50_best.pt")
        )
    )
    class_names_path: str = field(
        default_factory=lambda: os.getenv(
            "CLASS_NAMES_PATH", str(PROJECT_ROOT / "models" / "exported" / "class_names.json")
        )
    )
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "cpu"))
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "10")))
    gradcam_enabled: bool = field(default_factory=lambda: _env_flag("GRADCAM_ENABLED", True))
    cors_origins: list[str] = field(default_factory=lambda: _cors_origins())

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def _cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def get_settings() -> Settings:
    """Return a fresh settings object (read at startup)."""
    return Settings()
