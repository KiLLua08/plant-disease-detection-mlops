"""Baseline convolutional neural network.

A small from-scratch CNN used as the reference point for transfer learning.
It has roughly 1.3M parameters, so it trains on CPU for a demo and fits
comfortably in 4 GB of VRAM.
"""

from __future__ import annotations

import torch
from torch import nn


class BaselineCNN(nn.Module):
    """Four convolutional blocks followed by a global-pool + linear head.

    Args:
        num_classes: Number of output classes (38 for PlantVillage).
        dropout: Dropout probability before the classifier.
        in_channels: Input image channels (3 for RGB).
    """

    def __init__(self, num_classes: int = 38, dropout: float = 0.3, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            self._block(in_channels, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, 256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    @staticmethod
    def _block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits of shape ``(N, num_classes)``."""
        return self.classifier(self.features(x))

    @property
    def target_layer(self) -> nn.Module:
        """Layer used by Grad-CAM (last convolutional block)."""
        return self.features[3]
