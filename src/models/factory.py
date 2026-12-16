"""Model factory shared by training, evaluation, ONNX export and the API."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.models.cnn import BaselineCNN
from src.models.resnet import build_resnet50, gradcam_target_layer
from torch import nn

SUPPORTED_ARCHITECTURES = ("baseline_cnn", "resnet50")


class UnknownArchitectureError(ValueError):
    """Raised when the config names an architecture we do not implement."""


def build_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    dropout: float = 0.3,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Create a model by name.

    Raises:
        UnknownArchitectureError: For an unsupported architecture name.
    """
    name = architecture.lower()
    if name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes, dropout=dropout)
    if name == "resnet50":
        return build_resnet50(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=dropout,
        )
    raise UnknownArchitectureError(
        f"Unknown architecture '{architecture}'. Supported: {', '.join(SUPPORTED_ARCHITECTURES)}"
    )


def build_model_from_config(
    model_config: Mapping[str, Any],
    freeze_backbone: bool | None = None,
) -> nn.Module:
    """Create the model described by ``configs/model.yaml``."""
    return build_model(
        architecture=model_config["architecture"],
        num_classes=int(model_config["num_classes"]),
        pretrained=bool(model_config.get("pretrained", True)),
        dropout=float(model_config.get("dropout", 0.3)),
        freeze_backbone=(
            bool(model_config.get("freeze_backbone", False))
            if freeze_backbone is None
            else freeze_backbone
        ),
    )


def target_layer_for(model: nn.Module):
    """Return the convolutional layer used by Grad-CAM.

    Raises:
        ValueError: If the architecture is not supported by Grad-CAM.
    """
    from src.models.cnn import BaselineCNN

    if isinstance(model, BaselineCNN):
        return model.target_layer
    if hasattr(model, "layer4"):
        return gradcam_target_layer(model)
    raise ValueError(f"No Grad-CAM target layer defined for {type(model).__name__}")
