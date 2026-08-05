"""The differentiable surrogate for GPT's grading behaviour: a frozen
ResNet-50 encoder + a trainable linear head predicting score_ratio.

Per the paper, this proxy only partially captures the MLLM's behaviour
(weak correlation) -- it exists to make XAI attribution possible on a
black-box grader, not to reproduce it exactly.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from wwr.embeddings.resnet_encoder import ResNetEncoder


class ProxyModel(nn.Module):
    def __init__(self, encoder: ResNetEncoder | None = None):
        super().__init__()
        self.encoder = encoder or ResNetEncoder()
        self.head = nn.Linear(2048, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.head(features).squeeze(-1)
