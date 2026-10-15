"""M1: local binary pattern texture features + support vector machine.

Features: uniform LBP codes (P neighbours on a circle of radius R) computed on the grey-level
face crop; normalised histograms of the whole crop and of each cell of a grid x grid partition
are concatenated. With P = 8 and non-rotation-invariant uniform patterns there are 59 codes,
so the vector has 59 * (1 + grid^2) components.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURE_KEYS = ("size", "P", "R", "grid")


def n_codes(P: int) -> int:
    """Number of distinct non-rotation-invariant uniform LBP codes for ``P`` neighbours."""
    return P * (P - 1) + 3


def feature_dim(P: int, grid: int) -> int:
    """Length of the feature vector: one histogram for the crop plus one per grid cell."""
    return n_codes(P) * (1 + grid**2 if grid > 1 else 1)


def lbp_histogram(
    gray: np.ndarray, P: int = 8, R: float = 1.0, grid: int = 3
) -> np.ndarray:
    """LBP feature vector of one grey-level image.

    Args:
        gray: 2-D grey-level image.
        P: Number of neighbours.
        R: Radius.
        grid: The image is also split into ``grid x grid`` cells; 1 means no cells.

    Returns:
        Concatenated histograms (each sums to 1) of the whole image and of every cell,
        as float32 of length :func:`feature_dim`.
    """
    codes = local_binary_pattern(gray, P, R, method="nri_uniform").astype(np.int32)
    k = n_codes(P)

    def hist(block: np.ndarray) -> np.ndarray:
        """Normalised histogram of the codes in one block."""
        h = np.bincount(block.ravel(), minlength=k)[:k].astype(np.float32)
        return h / max(h.sum(), 1.0)

    feats = [hist(codes)]
    if grid > 1:
        H, W = codes.shape
        ys = np.linspace(0, H, grid + 1, dtype=int)
        xs = np.linspace(0, W, grid + 1, dtype=int)
        for i in range(grid):
            for j in range(grid):
                feats.append(hist(codes[ys[i] : ys[i + 1], xs[j] : xs[j + 1]]))
    return np.concatenate(feats)


def _features_for_file(
    path: Path, size: int, P: int, R: float, grid: int
) -> np.ndarray | None:
    """Read a crop as grey level, resize it to ``size`` and return its LBP vector."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if img.shape[0] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return lbp_histogram(img, P, R, grid)


def cache_key(params: dict, crop_paths: list[str]) -> str:
    """Key of the feature cache: a hash of the feature parameters and the ordered paths.

    The LBP code itself is not part of the key, so the cache must be cleared by hand when
    :func:`lbp_histogram` changes.
    """
    text = json.dumps(params, sort_keys=True) + "\n".join(crop_paths)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def extract_features(
    crop_paths: list[str],
    crops_root: Path,
    cfg: dict,
    cache_dir: Path | None = None,
    n_jobs: int = -1,
) -> np.ndarray:
    """LBP feature matrix for a list of crops, cached on disk.

    Args:
        crop_paths: Crop paths relative to ``crops_root``; the row order follows them.
        crops_root: Root folder of the crops.
        cfg: Feature parameters with the keys in :data:`FEATURE_KEYS`.
        cache_dir: Folder of ``lbp_<key>.npy`` files; no caching when None.
        n_jobs: Parallel workers for joblib.

    Returns:
        float32 matrix of shape ``(len(crop_paths), feature_dim)``; rows of unreadable
        crops are NaN.
    """
    params = {k: cfg[k] for k in FEATURE_KEYS}
    if cache_dir is not None:
        cache_file = Path(cache_dir) / f"lbp_{cache_key(params, crop_paths)}.npy"
        if cache_file.exists():
            return np.load(cache_file)

    feats = Parallel(n_jobs=n_jobs, batch_size=256)(
        delayed(_features_for_file)(
            crops_root / p, params["size"], params["P"], params["R"], params["grid"]
        )
        for p in crop_paths
    )
    dim = feature_dim(params["P"], params["grid"])
    X = np.stack(
        [f if f is not None else np.full(dim, np.nan, np.float32) for f in feats]
    ).astype(np.float32)

    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.save(cache_file, X)
    return X


def balanced_subsample(labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Indices of a random subsample with up to ``n // 2`` bona fide and ``n // 2`` attacks.

    Args:
        labels: 0 for bona fide, 1 for attacks.
        n: Target subsample size.
        seed: Seed of the sample.

    Returns:
        Sorted indices into ``labels``.
    """
    rng = np.random.default_rng(seed)
    idx = []
    for cls in (0, 1):
        pool = np.flatnonzero(labels == cls)
        idx.append(rng.choice(pool, size=min(n // 2, len(pool)), replace=False))
    return np.sort(np.concatenate(idx))


def make_svm(
    C: float, gamma_mult: float, n_features: int, seed: int = 0, kernel: str = "rbf"
) -> Pipeline:
    """Standardisation followed by a kernel SVM.

    Args:
        C: SVM regularisation.
        gamma_mult: Kernel width as a multiple of ``1 / n_features``.
        n_features: Number of input features.
        seed: Seed of the SVM.
        kernel: SVM kernel (``svm.kernel`` in the config).

    Returns:
        An unfitted scikit-learn pipeline; ``decision_function`` gives the attack score.
    """
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=C,
            kernel=kernel,
            gamma=gamma_mult / n_features,
            cache_size=2000,
            random_state=seed,
        ),
    )
