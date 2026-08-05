"""Frozen ResNet-50 feature extractor used both for reference-distance
similarity (Dref) and as the surrogate model's backbone in wwr.surrogate.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T

ENCODER_VERSION = "resnet50-imagenet-v1"


class ResNetEncoder(nn.Module):
    """ResNet-50 minus its final FC layer -> 2048-d feature vector per image."""

    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.body = nn.Sequential(*list(backbone.children())[:-1])
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x).squeeze(-1).squeeze(-1)


def build_preprocess() -> T.Compose:
    return T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
