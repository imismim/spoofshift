"""Datasets, joint image/map transforms and seeded data loaders for the CNN models.

A sample is a face crop from a manifest with its label (1 = attack) and, for the models with
an auxiliary target (M3a binary map, M3b pseudo-depth), a target map at the resolution of
the crop. Geometric augmentations are applied identically to the image and the map, colour
augmentations to the image only; the model's loss resizes the map to its head's resolution.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2
from torchvision.transforms.v2 import functional as F

MapFn = Callable[[dict[str, Any]], np.ndarray]


def _to_tensors(
    image: Image.Image, target_map: np.ndarray | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Convert a PIL image to a float CHW tensor in [0, 1] and a map to a 1HW tensor."""
    img = F.to_dtype(F.pil_to_tensor(image), torch.float32, scale=True)
    if target_map is None:
        return img, None
    return img, torch.as_tensor(np.asarray(target_map, dtype=np.float32))[None]


class EvalTransform:
    """Deterministic transform: resize to the input size and normalise.

    Args:
        cfg: The ``input`` section of ``configs/cnn_common.yaml``.
    """

    def __init__(self, cfg: dict) -> None:
        self.size = int(cfg["size"])
        self.mean, self.std = list(cfg["mean"]), list(cfg["std"])

    def __call__(
        self, image: Image.Image, target_map: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Transform one image and its optional map."""
        img, m = _to_tensors(image, target_map)
        size = [self.size, self.size]
        img = F.resize(
            img, size, interpolation=InterpolationMode.BILINEAR, antialias=True
        )
        if m is not None:
            m = F.resize(
                m, size, interpolation=InterpolationMode.BILINEAR, antialias=True
            )
        return F.normalize(img, self.mean, self.std), m


class TrainTransform(EvalTransform):
    """Random flip and resized crop shared by image and map, then colour jitter on the image.

    Random numbers come from torch, so loaders with a seeded generator are reproducible.

    Args:
        input_cfg: The ``input`` section of ``configs/cnn_common.yaml``.
        aug_cfg: The ``augment`` section of ``configs/cnn_common.yaml``.
    """

    def __init__(self, input_cfg: dict, aug_cfg: dict) -> None:
        super().__init__(input_cfg)
        self.hflip_p = float(aug_cfg["hflip_p"])
        self.scale = tuple(aug_cfg["crop_scale"])
        self.ratio = tuple(aug_cfg["crop_ratio"])
        self.jitter = v2.ColorJitter(
            brightness=aug_cfg["brightness"],
            contrast=aug_cfg["contrast"],
            saturation=aug_cfg["saturation"],
        )

    def __call__(
        self, image: Image.Image, target_map: np.ndarray | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Transform one image and its optional map with the same geometry."""
        img, m = _to_tensors(image, target_map)
        if torch.rand(1).item() < self.hflip_p:
            img = F.horizontal_flip(img)
            m = F.horizontal_flip(m) if m is not None else None
        top, left, h, w = _crop_params(img, self.scale, self.ratio)
        size = [self.size, self.size]
        img = F.resized_crop(
            img, top, left, h, w, size, InterpolationMode.BILINEAR, antialias=True
        )
        if m is not None:
            m = F.resized_crop(
                m, top, left, h, w, size, InterpolationMode.BILINEAR, antialias=True
            )
        img = self.jitter(img)
        return F.normalize(img, self.mean, self.std), m


def _crop_params(
    img: torch.Tensor, scale: tuple[float, float], ratio: tuple[float, float]
) -> tuple[int, int, int, int]:
    """Sample ``(top, left, height, width)`` of a random resized crop with torch RNG."""
    _, height, width = img.shape
    area = height * width
    log_ratio = torch.log(torch.tensor(ratio))
    for _ in range(10):
        target = area * torch.empty(1).uniform_(*scale).item()
        aspect = torch.exp(torch.empty(1).uniform_(*log_ratio.tolist())).item()
        w = round((target * aspect) ** 0.5)
        h = round((target / aspect) ** 0.5)
        if 0 < w <= width and 0 < h <= height:
            top = int(torch.randint(0, height - h + 1, (1,)).item())
            left = int(torch.randint(0, width - w + 1, (1,)).item())
            return top, left, h, w
    return 0, 0, height, width


class CropDataset(Dataset):
    """Face crops of a manifest with labels and optional auxiliary target maps.

    Args:
        df: Manifest rows with ``crop_path`` (relative to ``crops_root``) and ``label``.
        crops_root: Root folder of the crops.
        transform: :class:`TrainTransform` or :class:`EvalTransform`.
        map_fn: Function from a manifest row to an ``(H, W)`` target map at the crop's
            resolution; None for models without an auxiliary target.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        crops_root: Path,
        transform: EvalTransform,
        map_fn: MapFn | None = None,
    ) -> None:
        self.rows = df.reset_index(drop=True).to_dict("records")
        self.crops_root = Path(crops_root)
        self.transform = transform
        self.map_fn = map_fn

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """Sample ``i`` as a dict with ``image``, ``label``, ``index`` and maybe ``map``."""
        row = self.rows[i]
        image = Image.open(self.crops_root / row["crop_path"]).convert("RGB")
        target_map = self.map_fn(row) if self.map_fn is not None else None
        img, m = self.transform(image, target_map)
        out = {
            "image": img,
            "label": torch.tensor(float(row["label"])),
            "index": torch.tensor(i),
        }
        if m is not None:
            out["map"] = m
        return out


def _seed_worker(worker_id: int) -> None:
    """Seed numpy and random in a loader worker from torch's per-worker seed."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(
    dataset: Dataset, batch_size: int, shuffle: bool, seed: int, num_workers: int
) -> DataLoader:
    """A data loader whose shuffling and augmentation are reproducible for a seed.

    The generator fixes the shuffling and the base seed of every worker process, so with
    workers the augmentation is reproducible too. Without workers (``num_workers = 0``) the
    augmentation draws from the global torch generator, which the training loop seeds.

    Args:
        dataset: The dataset.
        batch_size: Samples per batch.
        shuffle: Shuffle every epoch (training) or keep the order (evaluation).
        seed: Seed of the loader's generator.
        num_workers: Worker processes; 0 loads in the main process.

    Returns:
        The data loader.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=num_workers > 0,
    )
