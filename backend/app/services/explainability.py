"""Explainability service: Grad-CAM overlay for the predicted class."""

from __future__ import annotations

import base64
import io
import logging

import numpy as np
from backend.app.services.prediction import ModelNotAvailableError, PredictionService
from PIL import Image
from src.models.factory import target_layer_for
from src.models.gradcam import GradCAM, overlay_heatmap

logger = logging.getLogger(__name__)


class ExplainabilityService:
    """Turn a prediction into a Grad-CAM overlay image."""

    def __init__(self, prediction_service: PredictionService) -> None:
        self.prediction_service = prediction_service

    def explain(self, image: Image.Image, class_index: int, alpha: float = 0.45) -> tuple[str, str]:
        """Return ``(base64_png_data_uri, target_layer_name)`` for ``class_index``.

        Raises:
            ModelNotAvailableError: If no PyTorch checkpoint can produce gradients.
        """
        import torch

        model, device = self.prediction_service.torch_model()
        layer = target_layer_for(model)
        batch = self.prediction_service.preprocess(image)

        with GradCAM(model, layer) as cam_generator:
            cam = cam_generator.generate(torch.from_numpy(batch).to(device), class_index)

        overlay = overlay_heatmap(image, cam, alpha=alpha)
        buffer = io.BytesIO()
        overlay.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        layer_name = _layer_name(model, layer)
        return f"data:image/png;base64,{encoded}", layer_name


def _layer_name(model: object, layer: object) -> str:
    for name, module in model.named_modules():  # type: ignore[attr-defined]
        if module is layer:
            return name or "features"
    return "unknown"


def probe_explainability(prediction_service: PredictionService) -> bool:
    """Return True when a Grad-CAM overlay can actually be produced.

    Runs a blank image through the full pipeline once at startup so the
    ``/health`` endpoint reports the truth instead of a guess.
    """
    try:
        image = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
        prediction = prediction_service.predict(image, top_k=1)
        ExplainabilityService(prediction_service).explain(image, prediction.class_index)
        return True
    except ModelNotAvailableError:
        return False
    except Exception as exc:  # keep /health resilient
        logger.warning("Grad-CAM self-test failed: %s", exc)
        return False
