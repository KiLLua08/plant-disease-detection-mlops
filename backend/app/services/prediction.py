"""Inference service.

The model is loaded once, at application startup, and reused by every request.
ONNX Runtime is preferred because it keeps the API process small; when only a
PyTorch checkpoint exists the service falls back to torch. If neither artifact
exists, requests fail with :class:`ModelNotAvailableError` instead of returning
invented predictions.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from backend.app.config import Settings
from PIL import Image
from src.data.preprocessing import prepare_image_array
from src.utils.config import load_config

logger = logging.getLogger(__name__)


class ModelNotAvailableError(RuntimeError):
    """Raised when no usable model artifact is present."""


class InvalidImageError(ValueError):
    """Raised when the uploaded file is not a usable image."""


@dataclass
class PredictionResult:
    """Outcome of a single-image prediction."""

    predicted_class: str
    class_index: int
    confidence: float
    top_predictions: list[dict[str, Any]]
    probabilities: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "class_index": self.class_index,
            "confidence": self.confidence,
            "top_predictions": self.top_predictions,
        }


class PredictionService:
    """Load once, predict many times."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.class_names: list[str] = []
        self.image_size: int = 224
        self.architecture: str = "unknown"
        self.backend: str | None = None
        self.device: str = "cpu"
        self._session: Any | None = None
        self._torch_model: Any | None = None
        self._torch_device: Any | None = None
        self._mean: list[float] | None = None
        self._std: list[float] | None = None
        self.load_errors: list[str] = []

    # ------------------------------------------------------------------ loading
    @property
    def model_loaded(self) -> bool:
        return self.backend is not None and bool(self.class_names)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def model_info(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "backend": self.backend or "torch",
            "num_classes": self.num_classes,
            "image_size": self.image_size,
            "device": self.device,
        }

    def load(self) -> None:
        """Load preprocessing metadata, then the first artifact that works."""
        self._load_preprocessing_config()
        onnx_path = Path(self.settings.onnx_model_path)
        checkpoint_path = Path(self.settings.checkpoint_path)

        if onnx_path.is_file():
            try:
                self._load_onnx(onnx_path)
            except Exception as exc:  # fall through to torch
                self.load_errors.append(f"ONNX load failed: {exc}")
                logger.warning("ONNX load failed (%s); trying PyTorch checkpoint", exc)

        if self.backend is None and checkpoint_path.is_file():
            try:
                self._load_torch(checkpoint_path)
            except Exception as exc:
                self.load_errors.append(f"Checkpoint load failed: {exc}")
                logger.warning("Checkpoint load failed: %s", exc)

        if self.backend is None:
            self.load_errors.append(
                "No model artifacts found. Train and export first:\n"
                "  python -m src.training.train --arch resnet50\n"
                "  python -m src.export.onnx_export"
            )
            logger.warning("Prediction service started without a model.")

    def _load_preprocessing_config(self) -> None:
        try:
            dataset = load_config("data")["dataset"]
            self.image_size = int(dataset.get("image_size", 224))
            self._mean = list(dataset.get("mean", [0.485, 0.456, 0.406]))
            self._std = list(dataset.get("std", [0.229, 0.224, 0.225]))
        except Exception as exc:
            self.load_errors.append(f"Could not read configs/data.yaml: {exc}")

    def _load_onnx(self, path: Path) -> None:
        import onnxruntime as ort

        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.backend = "onnx"
        self.architecture = path.stem
        self.device = "cpu"
        self._load_class_names(path)
        logger.info("Loaded ONNX model %s (%d classes)", path, self.num_classes)

    def _load_torch(self, path: Path) -> None:
        import torch
        from src.models.factory import build_model

        state = torch.load(path, map_location="cpu", weights_only=False)
        class_names = list(state.get("class_names") or [])
        if not class_names:
            raise ModelNotAvailableError("Checkpoint does not contain class names")
        self.class_names = class_names
        self.architecture = str(state.get("architecture", path.stem))
        self.image_size = int(state.get("image_size", self.image_size))

        device_name = self.settings.device if self.settings.device else "cpu"
        self.device = device_name if device_name != "cuda" or torch.cuda.is_available() else "cpu"
        model = build_model(
            architecture=self.architecture,
            num_classes=len(class_names),
            pretrained=False,
            dropout=0.0,
        )
        model.load_state_dict(state["model_state"])
        model.to(self.device).eval()
        self._torch_model = model
        self._torch_device = torch.device(self.device)
        self.backend = "torch"
        logger.info("Loaded PyTorch checkpoint %s (%d classes)", path, self.num_classes)

    def _load_class_names(self, onnx_path: Path) -> None:
        candidates = [Path(self.settings.class_names_path), onnx_path.parent / "class_names.json"]
        for candidate in candidates:
            if candidate.is_file():
                with candidate.open("r", encoding="utf-8") as handle:
                    names = json.load(handle)
                if isinstance(names, list) and names:
                    self.class_names = [str(name) for name in names]
                    return
        # Last resort: the checkpoint next to the export directory.
        checkpoint = Path(self.settings.checkpoint_path)
        if checkpoint.is_file():
            import torch

            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.class_names = [str(name) for name in state.get("class_names", [])]
            self.architecture = str(state.get("architecture", self.architecture))
        if not self.class_names:
            raise ModelNotAvailableError(
                f"class_names.json not found next to {onnx_path} and no checkpoint available"
            )

    # --------------------------------------------------------------- inference
    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Return the ``(1, 3, H, W)`` float32 array the model expects."""
        return prepare_image_array(image, self.image_size, self._mean, self._std)

    def predict_array(self, batch: np.ndarray) -> np.ndarray:
        """Return raw logits for a preprocessed batch.

        Raises:
            ModelNotAvailableError: If no model is loaded.
        """
        if not self.model_loaded:
            raise ModelNotAvailableError(
                "No trained model is loaded. " + " ".join(self.load_errors)
            )
        if self.backend == "onnx":
            input_name = self._session.get_inputs()[0].name
            logits = self._session.run(None, {input_name: batch.astype(np.float32)})[0]
            return np.asarray(logits)
        import torch

        assert self._torch_model is not None
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32))
            return self._torch_model(tensor.to(self._torch_device)).cpu().numpy()

    def predict(self, image: Image.Image, top_k: int | None = None) -> PredictionResult:
        """Predict the class of ``image`` and return the top-k probabilities."""
        started = time.perf_counter()
        batch = self.preprocess(image)
        logits = self.predict_array(batch)
        probabilities = _softmax(logits[0])
        k = max(1, min(top_k or self.settings.top_k, len(self.class_names)))
        order = np.argsort(-probabilities)[:k]
        top_predictions = [
            {
                "class_name": self.class_names[int(index)],
                "confidence": round(float(probabilities[index]), 6),
            }
            for index in order
        ]
        best = int(order[0])
        logger.debug("Prediction %.3fs: %s", time.perf_counter() - started, top_predictions[0])
        return PredictionResult(
            predicted_class=self.class_names[best],
            class_index=best,
            confidence=round(float(probabilities[best]), 6),
            top_predictions=top_predictions,
            probabilities=probabilities,
        )

    def get_validation_metrics(self) -> dict:
        """Load test metrics from the training summary JSON for the current architecture.

        Looks for ``models/checkpoints/{architecture}_training_summary.json`` and
        returns the ``test_metrics`` dict.  Returns ``{}`` when the file is absent
        or malformed so the endpoint never fails because of a missing artefact.
        """
        from src.utils.config import PROJECT_ROOT

        summary_path = (
            PROJECT_ROOT / "models" / "checkpoints" / f"{self.architecture}_training_summary.json"
        )
        try:
            with summary_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            metrics = data.get("test_metrics", {})
            return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        except FileNotFoundError:
            logger.debug("Training summary not found at %s", summary_path)
            return {}
        except Exception as exc:
            logger.warning("Could not load training summary at %s: %s", summary_path, exc)
            return {}

    def torch_model(self):
        """Return ``(model, device)`` for Grad-CAM, loading the checkpoint lazily.

        Raises:
            ModelNotAvailableError: If no PyTorch checkpoint exists.
        """
        import torch
        from src.models.factory import build_model

        if self._torch_model is not None:
            return self._torch_model, self._torch_device

        checkpoint = Path(self.settings.checkpoint_path)
        if not checkpoint.is_file():
            raise ModelNotAvailableError(
                "Grad-CAM needs a PyTorch checkpoint at "
                f"{checkpoint}. Train with `python -m src.training.train --arch resnet50`."
            )
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        class_names = list(state.get("class_names") or self.class_names)
        model = build_model(
            architecture=str(state.get("architecture", self.architecture)),
            num_classes=len(class_names),
            pretrained=False,
            dropout=0.0,
        )
        model.load_state_dict(state["model_state"])
        device = torch.device("cpu")  # Grad-CAM runs on CPU to save VRAM
        model.to(device).eval()
        self._torch_model = model
        self._torch_device = device
        return model, device


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)
