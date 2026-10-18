"""MobileNetV2 backbone with a binary head, the base of M2, M3a and M3b.

The model follows the contract of :mod:`spoofshift.train.loop`: ``forward`` returns a dict
with ``logit`` of shape ``(B,)``, higher meaning attack. M2 has only this head; M3a and M3b
add a map head on the same backbone, so the three models share every other component.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

FEATURE_CHANNELS = 1280


class MobileNetPAD(nn.Module):
    """MobileNetV2 features, global average pooling, dropout and one output logit.

    Args:
        weights: Name of a torchvision weight set (e.g. ``"IMAGENET1K_V2"``), or None to
            start from random weights.
        dropout: Dropout probability before the linear head.
    """

    def __init__(self, weights: str | None, dropout: float) -> None:
        super().__init__()
        w = MobileNet_V2_Weights[weights] if weights else None
        self.features = mobilenet_v2(weights=w).features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(FEATURE_CHANNELS, 1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logit of every image in a ``(B, 3, H, W)`` batch."""
        f = self.features(x)
        pooled = nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
        return {"logit": self.head(pooled).squeeze(1)}


def build_model(common_cfg: dict, model_cfg: dict) -> MobileNetPAD:
    """Build a CNN model from the shared and the model-specific configs.

    Args:
        common_cfg: ``configs/cnn_common.yaml``.
        model_cfg: ``configs/m2_*.yaml`` (and later the M3 configs).

    Returns:
        The model.

    Raises:
        ValueError: If the backbone or the auxiliary target is not supported yet.
    """
    backbone = common_cfg["backbone"]
    if backbone["arch"] != "mobilenet_v2":
        raise ValueError(f"unsupported backbone: {backbone['arch']}")
    if model_cfg.get("aux_target") is not None:
        raise ValueError(f"unsupported auxiliary target: {model_cfg['aux_target']}")
    return MobileNetPAD(backbone["weights"], float(backbone["dropout"]))
