"""Grad-CAM explainability.

Grad-CAM (Selvaraju et al., 2017) uses the gradients of a class score with
respect to the feature maps of the last convolutional layer. Those gradients
are global-average-pooled into one weight per channel; the weighted sum of the
channels, rectified (ReLU), is the class activation map. High values mark the
image regions that pushed the prediction towards that class.

The implementation uses forward/backward hooks only (no external package).
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch import nn


class GradCAM:
    """Compute class activation maps for one model.

    Args:
        model: Any image classifier.
        target_layer: Layer whose activations and gradients are captured.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output) -> None:  # noqa: ARG002
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:  # noqa: ARG002
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_index: int | None = None) -> np.ndarray:
        """Return a normalised CAM in ``[0, 1]`` with shape ``(H, W)``.

        Args:
            input_tensor: Preprocessed batch, shape ``(1, 3, H, W)``.
            class_index: Class to explain. Defaults to the argmax prediction.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self.model(input_tensor)
                if class_index is None:
                    class_index = int(logits.argmax(dim=1).item())
                score = logits[0, class_index]
                score.backward()

            if self.activations is None or self.gradients is None:
                raise RuntimeError("Grad-CAM hooks captured nothing; check target_layer")

            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * self.activations).sum(dim=1))[0]
            cam = cam.cpu().numpy()

            cam_min, cam_max = float(cam.min()), float(cam.max())
            if cam_max - cam_min > 1e-8:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)
            return cam.astype(np.float32)
        finally:
            self.model.train(was_training)

    def remove_hooks(self) -> None:
        """Detach the hooks (call this when the service is shut down)."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *exc_info) -> None:
        self.remove_hooks()


def colorize(cam: np.ndarray) -> np.ndarray:
    """Map a ``[0, 1]`` CAM to an RGB uint8 array with a jet-like colormap."""
    cam = np.clip(np.asarray(cam, dtype=np.float32), 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0, 1)
    green = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0, 1)
    blue = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0, 1)
    rgb = np.stack([red, green, blue], axis=-1)
    return (rgb * 255).astype(np.uint8)


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend the heatmap over ``image`` and return an RGB PIL image."""
    base = image.convert("RGB")
    height, width = base.size[1], base.size[0]
    cam_image = Image.fromarray(np.asarray(cam, dtype=np.float32), mode="F").resize(
        (width, height), Image.Resampling.BILINEAR
    )
    colored = colorize(np.asarray(cam_image)).astype(np.float32)
    original = np.asarray(base, dtype=np.float32)
    blended = (1.0 - alpha) * original + alpha * colored
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def save_overlay(overlay: Image.Image, path: str) -> str:
    """Save an overlay image as PNG and return the path."""
    overlay.save(path, format="PNG")
    return path
