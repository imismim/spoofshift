"""Tests for spoofshift.models.lbp_svm on synthetic images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from spoofshift.models import lbp_svm as m1

CFG = {"size": 32, "P": 8, "R": 1, "grid": 3}


def test_n_codes_and_dim() -> None:
    """59 uniform codes for P = 8; whole crop plus 9 cells gives 590 features."""
    assert m1.n_codes(8) == 59
    assert m1.feature_dim(8, 3) == 590
    assert m1.feature_dim(8, 1) == 59


@pytest.mark.parametrize("grid", [1, 3])
def test_lbp_histogram_shape_and_normalisation(grid: int) -> None:
    """Each histogram block sums to one."""
    rng = np.random.default_rng(0)
    gray = rng.integers(0, 256, (48, 48), dtype=np.uint8)
    h = m1.lbp_histogram(gray, 8, 1, grid)
    assert h.shape == (m1.feature_dim(8, grid),)
    assert h.dtype == np.float32
    np.testing.assert_allclose(h.reshape(-1, 59).sum(axis=1), 1.0, rtol=1e-5)


def test_lbp_histogram_flat_image_single_code() -> None:
    """A constant image has one LBP code everywhere except the one-pixel border."""
    h = m1.lbp_histogram(np.full((20, 20), 7, np.uint8), 8, 1, 1)
    assert h.max() == pytest.approx(18 * 18 / 400)


def _write_crops(root: Path, n: int) -> list[str]:
    """Save n random grey crops of different sizes and return their relative paths."""
    rng = np.random.default_rng(1)
    paths = []
    for i in range(n):
        side = 32 if i % 2 else 64
        rel = f"toy/{i}.png"
        (root / "toy").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / rel), rng.integers(0, 256, (side, side), np.uint8))
        paths.append(rel)
    return paths


def test_extract_features_matches_single_image(tmp_path: Path) -> None:
    """Rows equal the per-image features; an unreadable crop gives a NaN row."""
    paths = _write_crops(tmp_path, 3) + ["toy/missing.png"]
    X = m1.extract_features(paths, tmp_path, CFG, n_jobs=1)
    assert X.shape == (4, 590)
    gray = cv2.imread(str(tmp_path / paths[1]), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(X[1], m1.lbp_histogram(gray, 8, 1, 3))
    assert np.isnan(X[3]).all()


def test_extract_features_cache(tmp_path: Path) -> None:
    """The second call reads the cache; other parameters use another file."""
    crops, cache = tmp_path / "crops", tmp_path / "cache"
    paths = _write_crops(crops, 2)
    X1 = m1.extract_features(paths, crops, CFG, cache_dir=cache, n_jobs=1)
    (cache_file,) = cache.glob("lbp_*.npy")
    np.save(cache_file, np.zeros_like(X1))
    X2 = m1.extract_features(paths, crops, CFG, cache_dir=cache, n_jobs=1)
    assert (X2 == 0).all()
    m1.extract_features(paths, crops, {**CFG, "grid": 1}, cache_dir=cache, n_jobs=1)
    assert len(list(cache.glob("lbp_*.npy"))) == 2


def test_cache_key_depends_on_params_and_order() -> None:
    """The key changes with parameters and with the order of paths."""
    k = m1.cache_key(CFG, ["a", "b"])
    assert k == m1.cache_key(dict(reversed(CFG.items())), ["a", "b"])
    assert k != m1.cache_key({**CFG, "R": 2}, ["a", "b"])
    assert k != m1.cache_key(CFG, ["b", "a"])


def test_balanced_subsample() -> None:
    """Equal class counts, capped by the smaller class, deterministic per seed."""
    labels = np.array([0] * 30 + [1] * 8)
    idx = m1.balanced_subsample(labels, 20, seed=0)
    assert (labels[idx] == 0).sum() == 10
    assert (labels[idx] == 1).sum() == 8
    assert list(idx) == sorted(idx)
    np.testing.assert_array_equal(idx, m1.balanced_subsample(labels, 20, seed=0))
    assert not np.array_equal(idx, m1.balanced_subsample(labels, 20, seed=1))


def test_make_svm_separates_toy_data() -> None:
    """Attack scores from decision_function are higher for the attack class."""
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(0, 1, (50, 5)), rng.normal(3, 1, (50, 5))]
    y = np.r_[np.zeros(50), np.ones(50)]
    clf = m1.make_svm(1.0, 1.0, X.shape[1], seed=0).fit(X, y)
    s = clf.decision_function(X)
    assert s[y == 1].mean() > s[y == 0].mean()
    assert clf[-1].kernel == "rbf"
    assert clf[-1].gamma == pytest.approx(1 / 5)
