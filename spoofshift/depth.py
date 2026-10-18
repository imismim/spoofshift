"""Pseudo-depth targets for M3b from Depth Anything V2.

Depth Anything V2 predicts relative depth (larger = nearer) from a single RGB image. It is run
on the same face crops the models see; every map is min-max normalised to [0, 1] per crop and
stored as a small float16 ``.npy`` file next to the crop path under a depth cache folder. The
M3b target is this map for bona fide crops and an all-zero map for attacks, which are
expected to be flat (print, replay) or to lack a real face's depth.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Min-max normalise a depth map to [0, 1]; a constant map becomes all zeros."""
    d = np.asarray(depth, dtype=np.float32)
    lo, hi = float(d.min()), float(d.max())
    if hi - lo < 1e-6:
        return np.zeros_like(d)
    return (d - lo) / (hi - lo)


def depth_file(depth_root: Path, crop_path: str) -> Path:
    """Cache file of a crop's depth map: the crop path with a ``.npy`` suffix."""
    return Path(depth_root) / Path(crop_path).with_suffix(".npy")


def save_depth(path: Path, depth: np.ndarray, store_size: int) -> None:
    """Normalise, resize to ``store_size`` and save a depth map as float16."""
    d = cv2.resize(
        normalize_depth(depth), (store_size, store_size), interpolation=cv2.INTER_AREA
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, d.astype(np.float16))


def pseudo_depth_target(row: dict, size: int, depth_root: Path) -> np.ndarray:
    """M3b target: the stored depth map for bona fide crops, zeros for attacks.

    Defined at module level so that ``functools.partial(pseudo_depth_target, size=...,
    depth_root=...)`` can be pickled into data-loader worker processes.

    Args:
        row: Manifest row with ``label`` and ``crop_path``.
        size: Crop size; the map is resized to it so augmentation treats it like the image.
        depth_root: Depth cache folder.

    Raises:
        FileNotFoundError: If a bona fide crop has no depth map.
    """
    if int(row["label"]) == 1:
        return np.zeros((size, size), dtype=np.float32)
    path = depth_file(depth_root, row["crop_path"])
    if not path.is_file():
        raise FileNotFoundError(
            f"no pseudo-depth map for {row['crop_path']} in {depth_root}"
        )
    d = np.load(path).astype(np.float32)
    return cv2.resize(d, (size, size), interpolation=cv2.INTER_LINEAR)


class DepthEstimator:
    """Depth Anything V2 through Hugging Face transformers.

    Args:
        model_id: Model name on the Hugging Face hub.
        device: Torch device for inference.
    """

    def __init__(self, model_id: str, device: torch.device) -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, images_rgb: list[np.ndarray]) -> list[np.ndarray]:
        """Relative depth of RGB uint8 images, each at its own input resolution."""
        inputs = self.processor(images=images_rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        sizes = [img.shape[:2] for img in images_rgb]
        post = self.processor.post_process_depth_estimation(outputs, target_sizes=sizes)
        return [p["predicted_depth"].float().cpu().numpy() for p in post]
