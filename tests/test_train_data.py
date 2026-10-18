"""Tests for spoofshift.train.data on synthetic crops and maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from spoofshift.train import data as td

INPUT = {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}
AUG = {
    "hflip_p": 0.5,
    "crop_scale": [0.85, 1.0],
    "crop_ratio": [0.9, 1.1],
    "brightness": 0.2,
    "contrast": 0.2,
    "saturation": 0.1,
}


def _gradient_image(size: int = 40) -> tuple[Image.Image, np.ndarray]:
    """An image whose red channel and map both grow from left to right."""
    ramp = np.tile(np.linspace(0, 1, size, dtype=np.float32), (size, 1))
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[:, :, 0] = (ramp * 255).astype(np.uint8)
    return Image.fromarray(rgb), ramp


def test_eval_transform_shapes_and_normalisation() -> None:
    """Images are resized and normalised; maps are resized to the same size."""
    image, ramp = _gradient_image()
    img, m = td.EvalTransform(INPUT)(image, ramp)
    assert img.shape == (3, 32, 32)
    assert m.shape == (1, 32, 32)
    assert img.min() >= -1.0 - 1e-6 and img.max() <= 1.0 + 1e-6
    assert td.EvalTransform(INPUT)(image)[1] is None


def test_train_transform_keeps_image_and_map_aligned() -> None:
    """Flip and crop move the map with the image: the red ramp still matches the map."""
    image, ramp = _gradient_image()
    t = td.TrainTransform(
        INPUT, {**AUG, "brightness": 0, "contrast": 0, "saturation": 0}
    )
    torch.manual_seed(0)
    for _ in range(20):
        img, m = t(image, ramp)
        red = img[0] * 0.5 + 0.5
        assert torch.corrcoef(torch.stack([red.flatten(), m.flatten()]))[0, 1] > 0.99


def test_train_transform_flips_sometimes() -> None:
    """With p = 0.5 both orientations of the ramp appear."""
    image, ramp = _gradient_image()
    t = td.TrainTransform(INPUT, AUG)
    torch.manual_seed(1)
    slopes = {bool((t(image, ramp)[1][0, :, -1] > t(image, ramp)[1][0, :, 0]).all())}
    for _ in range(20):
        _, m = t(image, ramp)
        slopes.add(bool(m[0, 0, -1] > m[0, 0, 0]))
    assert slopes == {True, False}


def test_crop_params_inside_image() -> None:
    """Sampled crops lie inside the image with the requested area range."""
    img = torch.zeros(3, 50, 40)
    torch.manual_seed(2)
    for _ in range(50):
        top, left, h, w = td._crop_params(img, (0.85, 1.0), (0.9, 1.1))
        assert 0 <= top and top + h <= 50 and 0 <= left and left + w <= 40
        assert h * w >= 0.8 * 50 * 40


@pytest.fixture
def crops(tmp_path: Path) -> pd.DataFrame:
    """Four small crops on disk with alternating labels."""
    rows = []
    for i in range(4):
        rel = f"ds/{i}.jpg"
        (tmp_path / "ds").mkdir(exist_ok=True)
        Image.fromarray(np.full((40, 40, 3), 60 * i, np.uint8)).save(tmp_path / rel)
        rows.append({"crop_path": rel, "label": i % 2})
    return pd.DataFrame(rows)


def test_crop_dataset_with_and_without_map(tmp_path: Path, crops: pd.DataFrame) -> None:
    """Samples carry image, label and index; the map only when a map function is given."""
    ds = td.CropDataset(crops, tmp_path, td.EvalTransform(INPUT))
    s = ds[1]
    assert len(ds) == 4
    assert s["image"].shape == (3, 32, 32)
    assert s["label"].item() == 1.0
    assert s["index"].item() == 1
    assert "map" not in s
    with_map = td.CropDataset(
        crops,
        tmp_path,
        td.EvalTransform(INPUT),
        map_fn=lambda row: np.full((40, 40), float(row["label"]), np.float32),
    )
    assert with_map[1]["map"].shape == (1, 32, 32)
    assert with_map[1]["map"].mean().item() == pytest.approx(1.0)


def test_make_loader_is_reproducible(tmp_path: Path, crops: pd.DataFrame) -> None:
    """The same seed gives the same order and the same augmented images."""
    ds = td.CropDataset(crops, tmp_path, td.TrainTransform(INPUT, AUG))

    def run(seed: int, workers: int = 0) -> tuple[list[int], torch.Tensor]:
        """Order and images of one epoch; the global seed stands in for the training loop."""
        torch.manual_seed(seed)
        loader = td.make_loader(ds, 2, shuffle=True, seed=seed, num_workers=workers)
        batches = list(loader)
        order = torch.cat([b["index"] for b in batches]).tolist()
        return order, torch.cat([b["image"] for b in batches])

    order_a, images_a = run(5)
    order_b, images_b = run(5)
    assert order_a == order_b
    assert torch.equal(images_a, images_b)
    assert sorted(order_a) == [0, 1, 2, 3]


def test_make_loader_workers_reproducible(tmp_path: Path, crops: pd.DataFrame) -> None:
    """With workers, the loader seed alone fixes the augmentation."""
    ds = td.CropDataset(crops, tmp_path, td.TrainTransform(INPUT, AUG))

    def images(global_seed: int) -> torch.Tensor:
        """Images of one epoch with 2 workers after an arbitrary global seed."""
        torch.manual_seed(global_seed)
        loader = td.make_loader(ds, 2, shuffle=True, seed=3, num_workers=2)
        return torch.cat([b["image"] for b in loader])

    assert torch.equal(images(10), images(99))
