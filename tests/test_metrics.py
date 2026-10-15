"""Tests for spoofshift.metrics on synthetic scores with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spoofshift import metrics as mt


def test_threshold_at_bpcer_rejects_one_percent() -> None:
    """On the data it was computed from, about 1 % of bona fide scores reach tau."""
    rng = np.random.default_rng(0)
    bona = rng.normal(size=10_000)
    tau = mt.threshold_at_bpcer(bona, 0.01)
    assert (bona >= tau).mean() == pytest.approx(0.01, abs=1e-3)


def test_threshold_at_bpcer_exact_quantile() -> None:
    """tau is the 0.99 quantile with linear interpolation."""
    assert mt.threshold_at_bpcer(np.arange(101), 0.01) == pytest.approx(99.0)


def _frame() -> pd.DataFrame:
    """10 bona fide, 4 print and 2 replay images with chosen scores."""
    return pd.DataFrame(
        {
            "label": [0] * 10 + [1] * 6,
            "group": ["live"] * 10 + ["print"] * 4 + ["replay"] * 2,
            "score": [0.1] * 9 + [0.9] + [0.8, 0.7, 0.2, 0.6] + [0.3, 0.95],
        }
    )


def test_pad_metrics_known_values() -> None:
    """BPCER, per-group APCER, worst-group APCER, ACER and HTER at tau = 0.5."""
    m = mt.pad_metrics(_frame(), threshold=0.5)
    assert m["n_bona_fide"] == 10
    assert m["n_attack"] == 6
    assert m["bpcer"] == pytest.approx(0.1)
    assert m["apcer_by_group"] == {"print": 0.25, "replay": 0.5}
    assert m["apcer"] == 0.5
    assert m["acer"] == pytest.approx(0.3)
    assert m["hter"] == pytest.approx((2 / 6 + 0.1) / 2)
    assert set(m) == set(mt.METRIC_KEYS) | {"apcer_by_group"}


def test_pad_metrics_score_at_threshold_is_attack() -> None:
    """A score equal to tau is classified as an attack."""
    df = pd.DataFrame(
        {"label": [0, 1], "group": ["live", "print"], "score": [0.5, 0.5]}
    )
    m = mt.pad_metrics(df, threshold=0.5)
    assert m["bpcer"] == 1.0
    assert m["apcer"] == 0.0


def test_pad_metrics_single_class() -> None:
    """Without bona fide images BPCER, ACER and the ranking metrics are NaN."""
    df = _frame()
    m = mt.pad_metrics(df[df["label"] == 1], threshold=0.5)
    assert np.isnan(m["bpcer"])
    assert np.isnan(m["acer"])
    assert np.isnan(m["auc"])
    assert m["apcer"] == 0.5


def test_pad_metrics_rejects_nan_scores() -> None:
    """NaN scores would silently count as bona fide, so they are an error."""
    df = _frame()
    df.loc[0, "score"] = np.nan
    with pytest.raises(ValueError):
        mt.pad_metrics(df, threshold=0.5)


def test_pad_metrics_perfect_separation() -> None:
    """Perfectly separated scores give AUC 1, EER 0 and full detection at 1 % FPR."""
    df = pd.DataFrame(
        {
            "label": [0] * 50 + [1] * 50,
            "group": ["live"] * 50 + ["print"] * 50,
            "score": np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)],
        }
    )
    m = mt.pad_metrics(df, threshold=0.5)
    assert m["auc"] == 1.0
    assert m["eer"] == 0.0
    assert m["tpr_at_fpr1"] == 1.0
    assert m["acer"] == 0.0


def test_eer_random_scores_near_half() -> None:
    """Scores independent of the label give an EER close to 0.5."""
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 20_000)
    assert mt.eer(labels, rng.random(20_000)) == pytest.approx(0.5, abs=0.02)
