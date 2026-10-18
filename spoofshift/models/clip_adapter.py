"""M4 head: CLIP-Adapter on frozen CLIP image embeddings and a binary linear classifier.

Following CLIP-Adapter (Gao et al., 2023), a bottleneck MLP ``A`` refines the frozen image
embedding ``f`` and is mixed with it by a residual ratio ``alpha``:

    f' = alpha * A(f) + (1 - alpha) * f,     logit = w . f' + b

With ``alpha = 0`` the adapter is switched off and the model is exactly a linear probe on the
CLIP features. The head follows the contract of :mod:`spoofshift.train.loop`, so it is
trained by the same ``fit`` as the CNN models, with cached features in place of images.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class ClipAdapterHead(nn.Module):
    """Residual bottleneck adapter followed by a linear binary classifier.

    Args:
        dim: Embedding size (512 for ViT-B/16).
        reduction: Bottleneck factor; the hidden layer has ``dim // reduction`` units.
        alpha: Residual ratio in [0, 1]; 0 gives a linear probe.

    Raises:
        ValueError: If ``alpha`` is outside [0, 1].
    """

    def __init__(self, dim: int, reduction: int, alpha: float) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.adapter = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(dim // reduction, dim, bias=False),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(dim, 1)

    def forward(self, f: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logit of every embedding in a ``(B, dim)`` batch."""
        if self.alpha > 0:
            f = self.alpha * self.adapter(f) + (1.0 - self.alpha) * f
        return {"logit": self.classifier(f).squeeze(1)}


class FeatureDataset(Dataset):
    """Cached embeddings with labels, shaped like :class:`~spoofshift.train.data.CropDataset`.

    The embedding is returned under ``image`` so that the shared training loop can be used.

    Args:
        features: ``(N, dim)`` embeddings.
        labels: ``(N,)`` labels, 1 = attack.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        if len(features) != len(labels):
            raise ValueError("features and labels differ in length")
        self.features = torch.as_tensor(np.asarray(features, dtype=np.float32))
        self.labels = torch.as_tensor(np.asarray(labels, dtype=np.float32))

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """Embedding (as ``image``), label and index of sample ``i``."""
        return {
            "image": self.features[i],
            "label": self.labels[i],
            "index": torch.tensor(i),
        }
