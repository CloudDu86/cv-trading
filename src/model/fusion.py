"""
Multi-Timeframe Fusion Network with Cross-Attention
=====================================================

3 independent QuantVisionNet branches (1d, 4h, 1h), each producing a
512-dim feature vector. Trained from scratch — no ImageNet pretrained
weights. The 1h branch acts as Query and attends to the 1d/4h macro
context via MultiheadAttention, then is residually combined before
final 1536-dim concatenation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class QuantVisionNet(nn.Module):
    """Lightweight 4-layer CNN designed for financial chart images.

    No pretrained weights — trained from scratch on our candlestick data.

    Architecture: 4 conv blocks → global avg pool → linear projection → 512-dim

    Input:  [B, 3, 224, 224]
    Output: [B, 512]
    """

    def __init__(self) -> None:
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 3 -> 32, 224 -> 112
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2: 32 -> 64, 112 -> 56
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3: 64 -> 128, 56 -> 28
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 4: 128 -> 256, 28 -> 14
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)   # [B, 256, 14, 14]
        x = self.pool(x)       # [B, 256, 1, 1]
        x = self.projection(x) # [B, 512]
        return x


class MultiTimeframeFusionNet(nn.Module):
    """Multi-branch fusion network with cross-attention for candlestick classification.

    Architecture
    ------------
    - 3 x QuantVisionNet (512-dim each), all trainable from scratch
    - Cross-attention: 1h (Query) attends to 1d+4h context (Key/Value)
    - Residual: enhanced_1h = f_1h + attn_out
    - Concatenation: [f_1d, f_4h, enhanced_1h] -> 1536-dim
    - Classifier: 1536->256->64->num_classes with BN+Dropout

    Parameters
    ----------
    num_classes : int
        Number of output classes. Default 3.
    dropout_fc1 : float
        Dropout rate after first classifier FC. Default 0.6.
    dropout_fc2 : float
        Dropout rate after second classifier FC. Default 0.4.
    """

    def __init__(
        self,
        num_classes: int = 3,
        dropout_fc1: float = 0.6,
        dropout_fc2: float = 0.4,
    ) -> None:
        super().__init__()

        # Three independent branches — all trainable from scratch
        self.branch_1d = QuantVisionNet()
        self.branch_4h = QuantVisionNet()
        self.branch_1h = QuantVisionNet()

        # Cross-attention: 1h (Q) attends to 1d+4h macro context (K, V)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=8,
            batch_first=True,
            dropout=0.3,
        )

        # Classifier head: receives [f_1d, f_4h, enhanced_1h] = 512*3 = 1536
        self.classifier = nn.Sequential(
            nn.Linear(1536, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_fc1),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_fc2),
            nn.Linear(64, num_classes),
        )

        # Param count diagnostic
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total params: {total:,}  |  Trainable params: {trainable:,}")
        assert total == trainable, (
            f"FATAL: {total - trainable:,} frozen params detected. "
            f"All params must be trainable for from-scratch training!"
        )

    @staticmethod
    def _make_branch() -> QuantVisionNet:
        return QuantVisionNet()

    def forward(
        self,
        img_1d: torch.Tensor,
        img_4h: torch.Tensor,
        img_1h: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with cross-attention fusion.

        Parameters
        ----------
        img_1d, img_4h, img_1h : Tensor [B, 3, 224, 224]

        Returns
        -------
        logits : Tensor [B, num_classes]
        """
        # Branch features — each [B, 512]
        f_1d = self.branch_1d(img_1d)
        f_4h = self.branch_4h(img_4h)
        f_1h = self.branch_1h(img_1h)

        # Cross-attention: 1h micro-view queries 1d+4h macro context
        Q = f_1h.unsqueeze(1)                     # [B, 1, 512]
        K = V = torch.stack([f_1d, f_4h], dim=1)  # [B, 2, 512]
        attn_out, _ = self.cross_attn(Q, K, V)    # [B, 1, 512]
        attn_out = attn_out.squeeze(1)             # [B, 512]

        # Residual: enrich 1h with macro-attended context
        enhanced_1h = f_1h + attn_out              # [B, 512]

        # Concatenate for classification
        fused = torch.cat([f_1d, f_4h, enhanced_1h], dim=1)  # [B, 1536]
        return self.classifier(fused)
