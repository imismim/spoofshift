"""Face detection with RetinaFace (batch-face package) and square face cropping.

The same detector and the same cropping rule are used for every dataset, so that
pre-processing differences do not leak into the domain effect.

Importing the module sets ``PYTORCH_ENABLE_MPS_FALLBACK=1`` (unless already set) so that
RetinaFace operators missing on Apple MPS fall back to the CPU.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

Box = tuple[float, float, float, float]

CELEBA_BB_FRAME = 224


def pick_device(requested: str = "auto") -> tuple[str, int]:
    """Choose the device for batch_face.RetinaFace.

    Args:
        requested: ``"auto"`` (CUDA, then MPS, then CPU) or an explicit device name.

    Returns:
        ``(device, gpu_id)``; ``gpu_id`` is -1 for the CPU and 0 otherwise.
    """
    import torch

    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda", 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", 0
        return "cpu", -1
    return (requested, -1) if requested == "cpu" else (requested, 0)


class FaceDetector:
    """Thin wrapper around batch_face.RetinaFace that works on BGR images.

    Each detected face is a dict with ``box`` (x1, y1, x2, y2 in source pixels),
    ``kps`` (5x2 array of landmarks) and ``score``.

    Args:
        network: RetinaFace backbone, ``"resnet50"`` or ``"mobilenet"``.
        device: Device passed to :func:`pick_device`.
        threshold: Minimum detection score.
    """

    def __init__(
        self, network: str = "resnet50", device: str = "auto", threshold: float = 0.9
    ) -> None:
        from batch_face import RetinaFace

        self.device, gpu_id = pick_device(device)
        self.threshold = threshold
        self.model = RetinaFace(gpu_id=gpu_id, network=network, device=self.device)

    @staticmethod
    def _convert(faces: list[Any]) -> list[dict]:
        """Convert batch_face output tuples into face dicts."""
        out = []
        for box, kps, score in faces:
            x1, y1, x2, y2 = (float(v) for v in box)
            out.append(
                {
                    "box": (x1, y1, x2, y2),
                    "kps": np.asarray(kps, dtype=float),
                    "score": float(score),
                }
            )
        return out

    def detect(self, image_bgr: np.ndarray, max_size: int = 640) -> list[dict]:
        """Detect faces in one BGR image; see :meth:`detect_batch`."""
        return self.detect_batch([image_bgr], max_size)[0]

    def detect_batch(
        self, images_bgr: list[np.ndarray], max_size: int = 640
    ) -> list[list[dict]]:
        """Detect faces in a batch of BGR images of any sizes.

        Each image is downscaled so that its longer side is at most ``max_size`` before
        detection; boxes are returned in original image coordinates. batch_face subtracts
        BGR means internally, and ``cv=False`` tells it that the input is already BGR.

        Args:
            images_bgr: Images as HxWx3 uint8 BGR arrays.
            max_size: Longer side used for detection only.

        Returns:
            One list of face dicts per input image.
        """
        results = self.model(
            list(images_bgr), threshold=self.threshold, cv=False, max_size=max_size
        )
        return [self._convert(faces) for faces in results]


def select_face(faces: list[dict]) -> dict | None:
    """Pick the largest detected face; the presented face is the dominant one in PAD data.

    Args:
        faces: Face dicts with a ``box`` entry.

    Returns:
        The face with the largest box area, or None when the list is empty.
    """
    if not faces:
        return None
    return max(
        faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1])
    )


@dataclass
class CropResult:
    """A square face crop.

    Attributes:
        image: The crop resized to ``size x size``.
        square: ``(x0, y0, x1, y1)`` of the square in source coordinates; may exceed the image.
        pad_fraction: Share of the square that lies outside the source image.
    """

    image: np.ndarray
    square: tuple[int, int, int, int]
    pad_fraction: float


def square_box(box: Box, margin: float) -> tuple[int, int, int, int]:
    """Integer square ``(x0, y0, x1, y1)`` around the box centre, side ``margin * max(w, h)``.

    The square may extend beyond the image; :func:`square_crop` pads that part.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    side = max(x2 - x1, y2 - y1) * margin
    sx0, sy0 = round(float(cx - side / 2)), round(float(cy - side / 2))
    side_px = round(float(side))
    return sx0, sy0, sx0 + side_px, sy0 + side_px


def square_crop(image: np.ndarray, box: Box, margin: float, size: int) -> CropResult:
    """Crop a square around the box centre and resize it.

    The square side is ``margin * max(box width, box height)``; parts of the square outside
    the image are padded with black. Downscaling uses area interpolation, upscaling cubic.

    Args:
        image: Source image, HxW or HxWxC.
        box: Face box ``(x1, y1, x2, y2)``.
        margin: Ratio of the square side to the longer box side.
        size: Output side in pixels.

    Returns:
        The crop with its square and padding share.
    """
    h, w = image.shape[:2]
    sx0, sy0, sx1, sy1 = square_box(box, margin)

    pad_l, pad_t = max(0, -sx0), max(0, -sy0)
    pad_r, pad_b = max(0, sx1 - w), max(0, sy1 - h)
    crop = image[max(0, sy0) : min(h, sy1), max(0, sx0) : min(w, sx1)]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )

    area = float((sx1 - sx0) * (sy1 - sy0))
    inside = float((min(w, sx1) - max(0, sx0)) * (min(h, sy1) - max(0, sy0)))
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_CUBIC
    crop = cv2.resize(crop, (size, size), interpolation=interp)
    return CropResult(
        crop, (sx0, sy0, sx1, sy1), 1.0 - inside / area if area > 0 else 1.0
    )


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two ``(x1, y1, x2, y2)`` boxes; 0 when the union is empty."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_celeba_reference_box(
    image_path: Path, image_shape: tuple[int, ...]
) -> Box | None:
    """Read the bounding box shipped with CelebA-Spoof, used only for quality control.

    The file ``<stem>_BB.txt`` next to the image holds ``x y w h`` in a 224x224 frame,
    which is rescaled to the real image size.

    Args:
        image_path: Path to the image.
        image_shape: Shape of the loaded image.

    Returns:
        The box ``(x1, y1, x2, y2)`` in image pixels, or None when the file is missing
        or unreadable.
    """
    bb_file = image_path.with_name(image_path.stem + "_BB.txt")
    if not bb_file.is_file():
        return None
    try:
        vals = [float(v) for v in bb_file.read_text().split()[:4]]
    except ValueError:
        return None
    if len(vals) < 4:
        return None
    h, w = image_shape[:2]
    f = CELEBA_BB_FRAME
    x, y = vals[0] * w / f, vals[1] * h / f
    bw, bh = vals[2] * w / f, vals[3] * h / f
    return (x, y, x + bw, y + bh)
