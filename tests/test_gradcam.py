"""Tests for Grad-CAM (real gradients, no mock heatmaps)."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from src.models.cnn import BaselineCNN
from src.models.factory import target_layer_for
from src.models.gradcam import GradCAM, colorize, overlay_heatmap


def _model_and_input() -> tuple[BaselineCNN, torch.Tensor]:
    torch.manual_seed(0)
    model = BaselineCNN(num_classes=4)
    return model, torch.rand(1, 3, 64, 64)


def test_gradcam_returns_normalised_map_with_feature_map_shape() -> None:
    model, batch = _model_and_input()
    with GradCAM(model, target_layer_for(model)) as cam:
        heatmap = cam.generate(batch)
    # The baseline CNN's last block halves 64 -> 32 -> 16 -> 8 -> 4.
    assert heatmap.shape == (4, 4)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert np.isfinite(heatmap).all()


def test_gradcam_uses_real_gradients_per_class() -> None:
    model, batch = _model_and_input()
    with GradCAM(model, target_layer_for(model)) as cam:
        cam.generate(batch, class_index=0)
        first = cam.gradients.clone()
        cam.generate(batch, class_index=3)
        second = cam.gradients.clone()
    assert first.abs().sum() > 0, "Grad-CAM must backpropagate through the target layer"
    assert not torch.allclose(first, second), "different classes must give different gradients"


def test_gradcam_removes_hooks() -> None:
    model, batch = _model_and_input()
    cam = GradCAM(model, target_layer_for(model))
    cam.generate(batch)
    cam.remove_hooks()
    assert cam._handles == []


def test_colorize_returns_uint8_rgb() -> None:
    colours = colorize(np.linspace(0, 1, 16).reshape(4, 4))
    assert colours.shape == (4, 4, 3)
    assert colours.dtype == np.uint8


def test_overlay_keeps_original_image_size() -> None:
    model, batch = _model_and_input()
    image = Image.new("RGB", (320, 240), color=(30, 120, 40))
    with GradCAM(model, target_layer_for(model)) as cam:
        heatmap = cam.generate(batch)
    overlay = overlay_heatmap(image, heatmap)
    assert overlay.size == image.size
    assert overlay.mode == "RGB"
