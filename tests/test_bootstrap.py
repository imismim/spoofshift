"""Tests for spoofshift.bootstrap on synthetic scores with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score, roc_curve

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


def _ranking_reference(df: pd.DataFrame, weights=None) -> dict:
    """Worst-group 1 - AUC and EER from scikit-learn over every distinct threshold."""
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    auc_errors, eers = [], []
    for g in df.loc[df["label"] == 1, "group"].unique():
        keep = ((df["label"] == 0) | (df["group"] == g)).to_numpy()
        y, s = df["label"].to_numpy()[keep], df["score"].to_numpy()[keep]
        auc_errors.append(1.0 - roc_auc_score(y, s, sample_weight=w[keep]))
        fpr, tpr, _ = roc_curve(y, s, sample_weight=w[keep], drop_intermediate=False)
        i = int(np.argmin(np.abs(1.0 - tpr - fpr)))
        eers.append((fpr[i] + 1.0 - tpr[i]) / 2.0)
    return {"auc_error": max(auc_errors), "eer": max(eers)}


def _two_group_protocol(seed: int, n_subj: int = 30) -> pd.DataFrame:
    """A protocol with print and replay attacks and tied (rounded) scores."""
    df = _protocol(np.random.default_rng(seed), "print", 1.5, n_subj=n_subj)
    df.loc[(df.index % 5 == 0) & (df["label"] == 1), "group"] = "replay"
    df["score"] = df["score"].round(1)
    return df


def test_ranking_errors_match_sklearn_with_ties() -> None:
    """With unit weights 1, worst-group 1 - AUC and EER equal scikit-learn's."""
    df = _two_group_protocol(2)
    units = bs.unit_column(df, "subject")
    index = pd.Index(sorted(set(units)))
    blocks = bs.ranking_blocks(df, index.get_indexer(units))
    assert set(blocks) == {"print", "replay"}
    got = bs.ranking_errors_weighted(blocks, np.ones(len(index)))
    ref = _ranking_reference(df)
    assert got["auc_error"] == pytest.approx(ref["auc_error"])
    assert got["eer"] == pytest.approx(ref["eer"])


def test_ranking_weights_equal_copied_rows() -> None:
    """Weighting a unit equals duplicating its rows for 1 - AUC and EER."""
    df = _two_group_protocol(3, n_subj=6)
    units = bs.unit_column(df, "subject")
    index = pd.Index(sorted(set(units)))
    w = np.array([2.0, 0.0, 1.0, 3.0, 1.0, 0.0])
    blocks = bs.ranking_blocks(df, index.get_indexer(units))
    got = bs.ranking_errors_weighted(blocks, w)
    copied = pd.concat(
        [df[units == u] for u, k in zip(index, w) for _ in range(int(k))]
    )
    ref = _ranking_reference(copied)
    assert got["auc_error"] == pytest.approx(ref["auc_error"])
    assert got["eer"] == pytest.approx(ref["eer"])


def test_ranking_errors_skip_undrawn_groups() -> None:
    """A group without drawn attacks is left out; nothing drawn gives NaN."""
    df = pd.DataFrame(
        {
            "subject": ["a", "a", "b", "c"],
            "label": [0, 1, 1, 0],
            "group": ["live", "print", "replay", "live"],
            "score": [0.1, 0.9, 0.0, 0.2],
        }
    )
    index = pd.Index(["a", "b", "c"])
    blocks = bs.ranking_blocks(df, index.get_indexer(df["subject"]))
    only_a = bs.ranking_errors_weighted(blocks, np.array([1.0, 0.0, 1.0]))
    assert only_a == {"auc_error": 0.0, "eer": 0.0}
    with_b = bs.ranking_errors_weighted(blocks, np.ones(3))
    assert with_b["auc_error"] == 1.0
    none = bs.ranking_errors_weighted(blocks, np.zeros(3))
    assert np.isnan(none["auc_error"]) and np.isnan(none["eer"])


@pytest.mark.parametrize("metric", ["auc_error", "eer"])
def test_bootstrap_threshold_free_point_estimate(metric: str) -> None:
    """Point estimates of 1 - AUC and EER equal the seed-averaged reference values."""
    scores = _scores()
    taus = {0: 0.8, 1: 0.9}
    point, reps = bs.bootstrap_effects(
        scores, taus, PAIRS, n_boot=100, seed=0, metric=metric
    )
    direct = {
        p: np.mean([_ranking_reference(scores[(s, p)])[metric] for s in taus])
        for p in ["P0", "P1", "P2", "P3"]
    }
    for p, v in direct.items():
        assert point[p] == pytest.approx(v)
    assert point["domain"] == pytest.approx(direct["P2"] - direct["P0"])
    summary = bs.summarize(point, reps, 0.95)
    assert (summary["ci_low"] <= summary["estimate"]).all()
    assert (summary["estimate"] <= summary["ci_high"]).all()


def test_bootstrap_threshold_free_ignores_threshold_and_rejects_unknown() -> None:
    """1 - AUC does not depend on the thresholds; an unknown metric raises."""
    scores = _scores(seeds=(0,))
    a = bs.bootstrap_effects(scores, {0: 0.8}, PAIRS, 30, 1, metric="auc_error")
    b = bs.bootstrap_effects(scores, {0: -5.0}, PAIRS, 30, 1, metric="auc_error")
    assert a[0] == b[0]
    pd.testing.assert_frame_equal(a[1], b[1])
    with pytest.raises(ValueError):
        bs.bootstrap_effects(scores, {0: 0.8}, PAIRS, 1, 0, metric="hter")
