"""MobileNetV2 backbone with a binary head, the base of M2, M3a and M3b.

The model follows the contract of :mod:`spoofshift.train.loop`: ``forward`` returns a dict
with ``logit`` of shape ``(B,)``, higher meaning attack, which is also the score used for the
threshold. M2 has only this head. M3a and M3b add the same map head on the 14x14 features of
the backbone (block 13, 96 channels, as in pixel-wise binary supervision); its output
``map`` of shape ``(B, 1, 14, 14)`` in [0, 1] is supervised by the auxiliary target, which is
the only difference between M3a (binary map) and M3b (pseudo-depth).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

FEATURE_CHANNELS = 1280
MAP_BLOCK = 13
MAP_CHANNELS = 96
MAP_HIDDEN = 64
AUX_TARGETS = ("binary_map", "pseudo_depth")


class MobileNetPAD(nn.Module):
    """MobileNetV2 features, global average pooling, dropout and one output logit.

    Args:
        weights: Name of a torchvision weight set (e.g. ``"IMAGENET1K_V2"``), or None to
            start from random weights.
        dropout: Dropout probability before the linear head.
        with_map: Add the map head on the 14x14 features (M3a, M3b).
    """

    def __init__(
        self, weights: str | None, dropout: float, with_map: bool = False
    ) -> None:
        super().__init__()
        w = MobileNet_V2_Weights[weights] if weights else None
        self.features = mobilenet_v2(weights=w).features
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(FEATURE_CHANNELS, 1))
        self.map_head = (
            nn.Sequential(
                nn.Conv2d(MAP_CHANNELS, MAP_HIDDEN, 3, padding=1, bias=False),
                nn.BatchNorm2d(MAP_HIDDEN),
                nn.ReLU(inplace=True),
                nn.Conv2d(MAP_HIDDEN, 1, 1),
                nn.Sigmoid(),
            )
            if with_map
            else None
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logit, and the map when the model has a map head, for a ``(B, 3, H, W)`` batch."""
        out = {}
        for i, block in enumerate(self.features):
            x = block(x)
            if i == MAP_BLOCK and self.map_head is not None:
                out["map"] = self.map_head(x)
        pooled = nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        out["logit"] = self.head(pooled).squeeze(1)
        return out


def build_model(common_cfg: dict, model_cfg: dict) -> MobileNetPAD:
    """Build a CNN model from the shared and the model-specific configs.

    Args:
        common_cfg: ``configs/cnn_common.yaml``.
        model_cfg: ``configs/m2_*.yaml``, ``m3a_*.yaml`` or ``m3b_*.yaml``.

    Returns:
        The model; it has a map head exactly when the config names an auxiliary target.

    Raises:
        ValueError: If the backbone or the auxiliary target is not supported.
    """
    backbone = common_cfg["backbone"]
    if backbone["arch"] != "mobilenet_v2":
        raise ValueError(f"unsupported backbone: {backbone['arch']}")
    aux = model_cfg.get("aux_target")
    if aux is not None and aux not in AUX_TARGETS:
        raise ValueError(f"unsupported auxiliary target: {aux}")
    return MobileNetPAD(
        backbone["weights"], float(backbone["dropout"]), aux is not None
    )


def binary_map_target(row: dict, size: int) -> np.ndarray:
    """M3a target: a ``size x size`` map filled with the label (1 = attack, 0 = bona fide).

    ``size`` must be the crop size, so that geometric augmentation treats the map like the
    image. Defined at module level so that ``functools.partial(binary_map_target,
    size=...)`` can be pickled into data-loader worker processes.
    """
    return np.full((size, size), float(row["label"]), dtype=np.float32)
