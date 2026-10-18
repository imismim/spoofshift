"""Tests for spoofshift.bootstrap on synthetic scores with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spoofshift import bootstrap as bs
from spoofshift.metrics import pad_metrics

PAIRS = {"source": ["P0", "P1"], "target": ["P2", "P3"]}


def _protocol(
    rng: np.random.Generator, attack_group: str, shift: float, n_subj: int = 30
):
    """Scored rows: every subject has 4 bona fide and 4 attack images."""
    rows = []
    for s in range(n_subj):
        for _ in range(4):
            rows.append(
                {
                    "subject": f"s{s}",
                    "label": 0,
                    "group": "live",
                    "score": rng.normal(0, 1),
                }
            )
            rows.append(
                {
                    "subject": f"s{s}",
                    "label": 1,
                    "group": attack_group,
                    "score": rng.normal(shift, 1),
                    "presenter": f"p{s % 3}",
                }
            )
    return pd.DataFrame(rows)


def _scores(seeds=(0, 1)) -> dict:
    """Four protocols; the bona fide rows of a pair are shared."""
    out = {}
    for s in seeds:
        rng = np.random.default_rng(s)
        p0 = _protocol(rng, "print", 3.0)
        p1 = _protocol(rng, "mask_3d", 1.0)
        p1.loc[p1["label"] == 0] = p0.loc[p0["label"] == 0].to_numpy()
        p2 = _protocol(rng, "print", 2.0)
        p3 = _protocol(rng, "mask_3d", 0.5)
        p3.loc[p3["label"] == 0] = p2.loc[p2["label"] == 0].to_numpy()
        out.update({(s, "P0"): p0, (s, "P1"): p1, (s, "P2"): p2, (s, "P3"): p3})
    return out


def test_unit_counts_and_weighted_acer_match_pad_metrics() -> None:
    """With unit weights 1, ACER from counts equals ACER from the rows."""
    df = _protocol(np.random.default_rng(0), "print", 2.0)
    df.loc[df.index[::7], "group"] = "replay"
    counts = bs.unit_counts(df, 0.5, bs.unit_column(df, "subject"))
    assert bs.acer_weighted(counts, np.ones(len(counts))) == pytest.approx(
        pad_metrics(df, 0.5)["acer"]
    )


def test_weights_equal_copied_rows() -> None:
    """Drawing a subject twice equals duplicating its rows."""
    df = _protocol(np.random.default_rng(1), "print", 1.0, n_subj=5)
    counts = bs.unit_counts(df, 0.5, bs.unit_column(df, "subject"))
    w = np.array([2.0, 0.0, 1.0, 1.0, 1.0])
    copied = pd.concat(
        [df[df["subject"] == f"s{i}"] for i, k in enumerate(w) for _ in range(int(k))]
    )
    assert bs.acer_weighted(counts, w) == pytest.approx(
        pad_metrics(copied, 0.5)["acer"]
    )


def test_unit_column_presenter_falls_back_to_subject() -> None:
    """Bona fide rows and stand attacks keep the subject; presented attacks use the presenter."""
    df = pd.DataFrame(
        {
            "subject": ["a", "b", "c", "d"],
            "label": [0, 1, 1, 1],
            "presenter": ["hqwmca_0000", "hqwmca_0007", "hqwmca_0000", "csmad_Mask"],
        }
    )
    assert list(bs.unit_column(df, "presenter")) == ["a", "hqwmca_0007", "c", "d"]
    with pytest.raises(ValueError):
        bs.unit_column(df, "pai")


def test_bootstrap_point_estimate_and_interval() -> None:
    """The point estimate matches direct metrics and lies inside its interval."""
    scores = _scores()
    taus = {0: 0.8, 1: 0.9}
    point, reps = bs.bootstrap_effects(scores, taus, PAIRS, n_boot=200, seed=0)
    direct = {
        p: np.mean([pad_metrics(scores[(s, p)], taus[s])["acer"] for s in taus])
        for p in ["P0", "P1", "P2", "P3"]
    }
    for p, v in direct.items():
        assert point[p] == pytest.approx(v)
    assert point["interaction"] == pytest.approx(
        direct["P3"] - direct["P1"] - direct["P2"] + direct["P0"]
    )
    summary = bs.summarize(point, reps, 0.95)
    assert len(reps) == 200
    assert (summary["ci_low"] <= summary["estimate"]).all()
    assert (summary["estimate"] <= summary["ci_high"]).all()
    assert summary.loc["attack", "share_below_0"] < 0.05


def test_bootstrap_is_reproducible() -> None:
    """The same seed gives the same replicates; another seed gives others."""
    scores = _scores(seeds=(0,))
    _, a = bs.bootstrap_effects(scores, {0: 0.8}, PAIRS, n_boot=50, seed=3)
    _, b = bs.bootstrap_effects(scores, {0: 0.8}, PAIRS, n_boot=50, seed=3)
    pd.testing.assert_frame_equal(a, b)
    _, c = bs.bootstrap_effects(scores, {0: 0.8}, PAIRS, n_boot=50, seed=4)
    assert not a.equals(c)
