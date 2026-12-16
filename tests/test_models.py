"""Tests for both architectures and the model factory."""

from __future__ import annotations

import pytest
import torch
from src.models.cnn import BaselineCNN
from src.models.factory import (
    UnknownArchitectureError,
    build_model,
    build_model_from_config,
    target_layer_for,
)
from src.models.resnet import (
    build_resnet50,
    set_backbone_frozen,
    trainable_parameters,
    unfreeze_all,
)


def test_baseline_cnn_output_dimensions() -> None:
    model = BaselineCNN(num_classes=38).eval()
    with torch.no_grad():
        logits = model(torch.zeros(2, 3, 224, 224))
    assert tuple(logits.shape) == (2, 38)


def test_baseline_cnn_respects_num_classes() -> None:
    model = BaselineCNN(num_classes=5).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 64, 64)).shape[1] == 5


def test_resnet50_output_dimensions() -> None:
    model = build_resnet50(num_classes=38, pretrained=False).eval()
    with torch.no_grad():
        logits = model(torch.zeros(1, 3, 224, 224))
    assert tuple(logits.shape) == (1, 38)


def test_resnet50_freeze_and_unfreeze() -> None:
    model = build_resnet50(num_classes=10, pretrained=False, freeze_backbone=True)
    frozen_count = trainable_parameters(model)
    assert frozen_count > 0
    assert frozen_count < sum(p.numel() for p in model.parameters())
    assert all(
        not p.requires_grad for name, p in model.named_parameters() if not name.startswith("fc.")
    )

    unfreeze_all(model)
    assert trainable_parameters(model) == sum(p.numel() for p in model.parameters())


def test_set_backbone_frozen_keeps_head_trainable() -> None:
    model = build_resnet50(num_classes=4, pretrained=False)
    set_backbone_frozen(model, frozen=True)
    assert all(p.requires_grad for p in model.fc.parameters())


def test_factory_builds_both_architectures() -> None:
    assert isinstance(build_model("baseline_cnn", 3, pretrained=False), BaselineCNN)
    assert isinstance(build_model("resnet50", 3, pretrained=False), torch.nn.Module)


def test_factory_rejects_unknown_architecture() -> None:
    with pytest.raises(UnknownArchitectureError, match="Unknown architecture"):
        build_model("vgg99", 3)


def test_target_layer_for_each_architecture() -> None:
    cnn = build_model("baseline_cnn", 3, pretrained=False)
    resnet = build_model("resnet50", 3, pretrained=False)
    assert target_layer_for(cnn) is cnn.features[3]
    assert target_layer_for(resnet) is resnet.layer4


def test_build_model_from_config_uses_config_values() -> None:
    config = {
        "architecture": "baseline_cnn",
        "num_classes": 7,
        "pretrained": False,
        "dropout": 0.1,
        "freeze_backbone": False,
    }
    model = build_model_from_config(config)
    assert model.classifier[-1].out_features == 7
