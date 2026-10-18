"""Agreement of pseudo-depth with Kinect depth on 3DMAD.

3DMAD stores a raw 11-bit Kinect depth map next to every colour frame, but the two cameras
are not registered: the face in the depth map is offset from the face in the colour frame by
a distance-dependent shift of tens of pixels. For every frame the offset is estimated from
the Kinect depth alone, as the shift of the colour face box that puts most of the nearest
depth pixels inside it; the pseudo-depth is not used, so the alignment cannot favour it.
The depth map is then cut with the same square as the colour crop (nearest-neighbour
resizing, so invalid pixels stay invalid) and compared with the pseudo-depth by Pearson and
Spearman correlation over valid pixels, on the whole crop and inside the face box.
Kinect values grow with distance, pseudo-depth grows with nearness, so the Kinect map is
negated before correlating.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import pearsonr, spearmanr

from spoofshift.preprocess.face_crop import Box, square_box


def valid_mask(depth: np.ndarray, invalid: tuple[int, ...]) -> np.ndarray:
    """Pixels whose raw Kinect value is not one of the ``invalid`` codes."""
    return ~np.isin(depth, invalid)


def estimate_shift(
    depth: np.ndarray,
    box: Box,
    invalid: tuple[int, ...],
    max_px: int,
    step_px: int,
    near_quantile: float,
) -> tuple[int, int]:
    """Offset ``(dx, dy)`` of the face in the depth map relative to the colour box.

    Args:
        depth: Raw Kinect depth map, ``(H, W)``.
        box: Face box ``(x1, y1, x2, y2)`` in the colour frame.
        invalid: Raw values that mean "no depth".
        max_px: Largest absolute shift tried in each axis.
        step_px: Grid step of the search.
        near_quantile: Share of the nearest valid pixels that forms the near region.

    Returns:
        The shift with the largest share of near pixels inside the shifted box; among
        equal shares the smallest shift wins, so ties do not drift to the search border.
    """
    valid = valid_mask(depth, invalid)
    if not valid.any():
        return 0, 0
    near = valid & (depth <= np.quantile(depth[valid], near_quantile))
    h, w = depth.shape
    x1, y1, x2, y2 = (round(float(v)) for v in box)
    best, best_share = (0, 0), -1.0
    for dx in range(-max_px, max_px + 1, step_px):
        for dy in range(-max_px, max_px + 1, step_px):
            xs = slice(max(0, x1 + dx), min(w, x2 + dx))
            ys = slice(max(0, y1 + dy), min(h, y2 + dy))
            region = near[ys, xs]
            share = float(region.mean()) if region.size else 0.0
            closer = dx * dx + dy * dy < best[0] ** 2 + best[1] ** 2
            if share > best_share or (share == best_share and closer):
                best, best_share = (dx, dy), share
    return best


def crop_depth(
    depth: np.ndarray, box: Box, shift: tuple[int, int], margin: float, size: int
) -> np.ndarray:
    """Cut the depth map with the colour crop's square, moved by ``shift``.

    Parts of the square outside the map are filled with 0 (invalid) and the result is
    resized with nearest-neighbour interpolation, so invalid pixels never mix with depth.

    Returns:
        A ``(size, size)`` float32 map of raw Kinect values.
    """
    dx, dy = shift
    x0, y0, x1, y1 = square_box(
        (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy), margin
    )
    h, w = depth.shape
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = depth[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_NEAREST)


def face_region(size: int, margin: float) -> tuple[slice, slice]:
    """Rows and columns of the crop covered by the face box (the central ``1 / margin``)."""
    inner = round(size / margin)
    start = (size - inner) // 2
    return slice(start, start + inner), slice(start, start + inner)


def depth_agreement(
    pseudo: np.ndarray, kinect: np.ndarray, invalid: tuple[int, ...]
) -> dict[str, float]:
    """Pearson and Spearman correlation of pseudo-depth with negated Kinect depth.

    Args:
        pseudo: Pseudo-depth crop, larger = nearer.
        kinect: Raw Kinect crop of the same size, larger = farther.
        invalid: Raw values that mean "no depth".

    Returns:
        ``pearson``, ``spearman`` and ``n_valid``; NaN correlations when fewer than three
        valid pixels or either map is constant there.
    """
    ok = valid_mask(kinect, invalid)
    n = int(ok.sum())
    nan = float("nan")
    if n < 3:
        return {"pearson": nan, "spearman": nan, "n_valid": n}
    a, b = pseudo[ok].astype(np.float64), -kinect[ok].astype(np.float64)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"pearson": nan, "spearman": nan, "n_valid": n}
    return {
        "pearson": float(pearsonr(a, b).statistic),
        "spearman": float(spearmanr(a, b).statistic),
        "n_valid": n,
    }
