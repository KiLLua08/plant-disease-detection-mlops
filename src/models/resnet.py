"""ResNet50 transfer-learning model.

The ImageNet backbone is loaded with torchvision weights, the 1000-class head is
replaced by a dropout + linear head for PlantVillage, and the backbone can be
frozen for the first epochs so fine-tuning fits in 4 GB of VRAM.
"""

from __future__ import annotations

import logging

from torch import nn
from torchvision import models

logger = logging.getLogger(__name__)


def build_resnet50(
    num_classes: int = 38,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Return a ResNet50 whose head matches ``num_classes``.

    Args:
        num_classes: Number of PlantVillage classes.
        pretrained: Load ImageNet weights (needs a first-run download).
        freeze_backbone: Freeze every layer except the new classifier.
        dropout: Dropout probability in the classifier head.
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    try:
        model = models.resnet50(weights=weights)
    except Exception as exc:  # offline machine or download failure
        if pretrained:
            logger.warning("Could not load ImageNet weights (%s). Using random init.", exc)
            model = models.resnet50(weights=None)
        else:
            raise

    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    if freeze_backbone:
        set_backbone_frozen(model, frozen=True)
    return model


def set_backbone_frozen(model: nn.Module, frozen: bool) -> None:
    """Freeze or unfreeze all parameters except the classifier head.

    BatchNorm running statistics are kept frozen as well, which is the correct
    behaviour for fine-tuning a pretrained backbone on a small dataset.
    """
    head_prefix = "fc."
    for name, parameter in model.named_parameters():
        parameter.requires_grad = not frozen or name.startswith(head_prefix)
    if frozen:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()


def unfreeze_all(model: nn.Module) -> None:
    """Make every parameter trainable again (start of the fine-tuning phase)."""
    for parameter in model.parameters():
        parameter.requires_grad = True


def trainable_parameters(model: nn.Module) -> int:
    """Return the number of parameters that require a gradient."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Return the last convolutional stage (``layer4``) of a ResNet."""
    if not hasattr(model, "layer4"):
        raise AttributeError("Grad-CAM for ResNet expects a 'layer4' attribute")
    return model.layer4  # type: ignore[return-value]


class ResNetGradCAMMixin:  # documentation only, kept for type checkers
    """ResNet50 models expose ``layer4`` as their Grad-CAM target."""

    layer4: nn.Module
