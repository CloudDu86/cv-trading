"""
Single-Timeframe Baseline Model
=================================

ResNet18 pretrained on ImageNet, with frozen early layers and a
3-class classification head (Short / Hold / Long).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class SingleTFBaseline(nn.Module):
    """ResNet18 baseline for single-timeframe candlestick classification.

    Parameters
    ----------
    num_classes : int
        Number of output classes. Default 3 (short, hold, long).
    freeze_until : int
        Freeze the first N layer groups of ResNet18.
        0 = freeze nothing, 3 = freeze conv1+bn1+layer1+layer2+layer3.
    dropout : float
        Dropout probability before the final FC layer.
    """

    def __init__(
        self,
        num_classes: int = 3,
        freeze_until: int = 3,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Freeze early layers: conv1, bn1, relu, maxpool, layer1, layer2, layer3
        freeze_groups = [
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1,   # group 1
            backbone.layer2,   # group 2
            backbone.layer3,   # group 3
        ]
        # Groups 0 = conv1/bn1/relu/maxpool (always frozen if freeze_until >= 1)
        # The first 4 modules are "group 0", then layer1=group1, layer2=group2, layer3=group3
        # So freeze_until=3 freezes everything up to and including layer3
        n_modules_to_freeze = 4 + freeze_until  # 4 stem modules + N layer groups
        for i, module in enumerate(freeze_groups):
            if i < n_modules_to_freeze:
                for param in module.parameters():
                    param.requires_grad = False

        # Keep everything except the original fc
        self.features = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
            backbone.avgpool,
        )

        # New classification head
        in_features = backbone.fc.in_features  # 512 for ResNet18
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : Tensor of shape [B, 3, 224, 224]

        Returns
        -------
        Tensor of shape [B, num_classes] (logits).
        """
        feat = self.features(x)
        return self.classifier(feat)
