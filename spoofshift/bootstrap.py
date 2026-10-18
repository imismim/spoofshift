"""Subject-level bootstrap of ACER and of the two-factor effects.

A replicate draws subjects with replacement within each dataset and keeps all their rows, so
the dependence between images of one person is respected. The two protocols of a pair (P0/P1
on CelebA-Spoof, P2/P3 on HQ-WMCA) share their bona fide subjects and are resampled with the
same draw; the two datasets are resampled independently. Every seed's frozen threshold is
applied to its own scores, the protocol ACERs are averaged over seeds, and the effects are
computed from the averages:

    attack = E(P1) - E(P0),  domain = E(P2) - E(P0),  interaction = E(P3) - E(P1) - E(P2) + E(P0)

For speed every resampling unit is summarised once by counts (bona fide images and those
rejected, attack images and those missed per attack group); a replicate is then a weighted
sum of these counts with the number of times each unit was drawn, which equals copying the
rows. ``unit="presenter"`` resamples HQ-WMCA-style attacks by the person who presented them,
falling back to the subject for bona fide rows and attacks on a stand.

The same design is available for two threshold-free error measures, so that a shift of the
frozen threshold can be told apart from a loss of separability: ``auc_error`` = 1 - AUC and
``eer``. Both are computed per attack group against all bona fide rows and the worst group is
kept, as for APCER. Their weighted versions use one score ordering per attack group, so a
replicate only needs cumulative sums of the drawn weights. The draws depend only on the
resampling units and the seed, so every metric sees the same replicates.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from spoofshift.evaluation import two_factor_effects

STAND_SUFFIXES = ("_0000", "_Mask")
METRICS = ("acer", "auc_error", "eer")


def unit_column(df: pd.DataFrame, unit: str) -> pd.Series:
    """Resampling unit of every row: the subject, or the presenter of a presented attack.

    Raises:
        ValueError: If ``unit`` is neither ``"subject"`` nor ``"presenter"``.
    """
    if unit == "subject":
        return df["subject"].astype(str)
    if unit != "presenter":
        raise ValueError(f"unknown resampling unit: {unit}")
    if "presenter" not in df.columns:
        return df["subject"].astype(str)
    presenter = df["presenter"].fillna("").astype(str)
    by_person = (
        (df["label"] == 1) & (presenter != "") & ~presenter.str.endswith(STAND_SUFFIXES)
    )
    return presenter.where(by_person, df["subject"].astype(str))


def unit_counts(df: pd.DataFrame, threshold: float, units: pd.Series) -> pd.DataFrame:
    """Per-unit error counts at a threshold.

    Args:
        df: Scored rows with ``label``, ``group`` and ``score``.
        threshold: Frozen threshold; ``score >= threshold`` means attack.
        units: Resampling unit of every row.

    Returns:
        One row per unit with ``bona_n`` and ``bona_rej`` and, for every attack group
        ``g``, ``g_n`` and ``g_miss``.
    """
    pred_attack = df["score"].to_numpy() >= threshold
    frame = pd.DataFrame(
        {
            "unit": units.to_numpy(),
            "group": df["group"].to_numpy(),
            "label": df["label"].to_numpy(),
            "err": np.where(df["label"].to_numpy() == 0, pred_attack, ~pred_attack),
        }
    )
    frame["key"] = np.where(frame["label"] == 0, "bona", frame["group"])
    agg = (
        frame.groupby(["unit", "key"])["err"]
        .agg(["size", "sum"])
        .unstack("key", fill_value=0)
    )
    out = pd.DataFrame(index=agg.index)
    for key in agg.columns.get_level_values(1).unique():
        prefix = "bona" if key == "bona" else key
        out[f"{prefix}_n"] = agg[("size", key)]
        out[f"{prefix}_rej" if key == "bona" else f"{prefix}_miss"] = agg[("sum", key)]
    return out.fillna(0)


def acer_weighted(counts: pd.DataFrame, weights: np.ndarray) -> float:
    """ACER = (worst-group APCER + BPCER) / 2 from unit counts weighted by draw multiplicity.

    Groups and bona fide without any drawn image are left out; NaN when either side is empty.
    """
    w = np.asarray(weights, dtype=np.float64)
    bona_n = float(w @ counts["bona_n"].to_numpy()) if "bona_n" in counts else 0.0
    if bona_n == 0:
        return float("nan")
    bpcer = float(w @ counts["bona_rej"].to_numpy()) / bona_n
    apcers = []
    for col in counts.columns:
        if col.endswith("_n") and col != "bona_n":
            n = float(w @ counts[col].to_numpy())
            if n > 0:
                apcers.append(float(w @ counts[col[:-2] + "_miss"].to_numpy()) / n)
    return (max(apcers) + bpcer) / 2.0 if apcers else float("nan")


def ranking_blocks(
    df: pd.DataFrame, positions: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Score ordering of bona fide rows against each attack group, prepared for weighting.

    Args:
        df: Scored rows with ``label``, ``group`` and ``score``.
        positions: Index of every row's resampling unit in the weight vector.

    Returns:
        For every attack group: the unit positions and the attack flags of the bona fide and
        group rows sorted by decreasing score, and the last sorted index of every block of
        equal scores (the distinct thresholds of the ROC curve).
    """
    label = df["label"].to_numpy()
    group = df["group"].to_numpy()
    score = df["score"].to_numpy(dtype=np.float64)
    positions = np.asarray(positions)
    blocks = {}
    for g in pd.unique(group[label == 1]):
        keep = (label == 0) | ((label == 1) & (group == g))
        s = score[keep]
        order = np.argsort(-s, kind="stable")
        s_sorted = s[order]
        ends = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
        blocks[str(g)] = (positions[keep][order], label[keep][order] == 1, ends)
    return blocks


def ranking_errors_weighted(
    blocks: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    weights: np.ndarray,
) -> dict[str, float]:
    """Worst-group 1 - AUC and EER from rows weighted by their unit's draw multiplicity.

    The ROC curve runs over every distinct score, so the trapezoidal AUC equals the
    Mann-Whitney statistic with ties counted as one half, and the EER is the mean of the
    false positive and false negative rates at the ROC point where they are closest. Groups
    without drawn attack rows are left out.

    Args:
        blocks: Output of :func:`ranking_blocks`.
        weights: Draw multiplicity of every unit.

    Returns:
        ``auc_error`` and ``eer``; NaN when no bona fide or no attack row is drawn.
    """
    w_units = np.asarray(weights, dtype=np.float64)
    auc_errors, eers = [], []
    for pos, is_attack, ends in blocks.values():
        w = w_units[pos]
        tp = np.cumsum(np.where(is_attack, w, 0.0))[ends]
        fp = np.cumsum(np.where(is_attack, 0.0, w))[ends]
        if tp[-1] == 0 or fp[-1] == 0:
            continue
        tpr = np.r_[0.0, tp / tp[-1]]
        fpr = np.r_[0.0, fp / fp[-1]]
        auc_errors.append(
            1.0 - float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
        )
        fnr = 1.0 - tpr
        i = int(np.argmin(np.abs(fnr - fpr)))
        eers.append(float((fpr[i] + fnr[i]) / 2.0))
    if not auc_errors:
        return {"auc_error": float("nan"), "eer": float("nan")}
    return {"auc_error": max(auc_errors), "eer": max(eers)}


def bootstrap_effects(
    scores: Mapping[tuple[int, str], pd.DataFrame],
    thresholds: Mapping[int, float],
    pairs: Mapping[str, list[str]],
    n_boot: int,
    seed: int,
    unit: str = "subject",
    metric: str = "acer",
) -> tuple[dict[str, float], pd.DataFrame]:
    """Point estimates and bootstrap replicates of a protocol metric and its effects.

    Args:
        scores: Scored rows by (model seed, protocol), for every seed and every protocol of
            ``pairs``.
        thresholds: Frozen threshold by model seed; used by ``acer`` only, but its keys
            define the seeds for every metric.
        pairs: Protocols resampled together, e.g. ``{"source": ["P0", "P1"],
            "target": ["P2", "P3"]}``; together they must contain P0-P3.
        n_boot: Number of replicates.
        seed: Seed of the resampling.
        unit: ``"subject"`` or ``"presenter"``.
        metric: One of :data:`METRICS`.

    Returns:
        The point estimate (the metric per protocol and the effects, seeds averaged) and one
        row per replicate with the same columns. The same ``seed`` and ``unit`` give the
        same draws for every metric.

    Raises:
        ValueError: If ``metric`` is unknown.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric: {metric}")
    rng = np.random.default_rng(seed)
    seeds = sorted(thresholds)
    groups = {}
    for name, protocols in pairs.items():
        units_all = sorted(
            set().union(
                *(
                    set(unit_column(scores[(s, p)], unit))
                    for s in seeds
                    for p in protocols
                )
            )
        )
        index = pd.Index(units_all)
        if metric == "acer":
            parts = {
                (s, p): unit_counts(
                    scores[(s, p)], thresholds[s], unit_column(scores[(s, p)], unit)
                ).reindex(index, fill_value=0)
                for s in seeds
                for p in protocols
            }
        else:
            parts = {
                (s, p): ranking_blocks(
                    scores[(s, p)],
                    index.get_indexer(unit_column(scores[(s, p)], unit)),
                )
                for s in seeds
                for p in protocols
            }
        groups[name] = (index, protocols, parts)

    def protocol_value(part, weights: np.ndarray) -> float:
        """The chosen metric of one (seed, protocol) for one set of unit weights."""
        if metric == "acer":
            return acer_weighted(part, weights)
        return ranking_errors_weighted(part, weights)[metric]

    def evaluate(weights: dict[str, np.ndarray]) -> dict[str, float]:
        """Seed-averaged metric per protocol and the effects for one set of unit weights."""
        value = {}
        for name, (_, protocols, parts) in groups.items():
            for p in protocols:
                value[p] = float(
                    np.mean(
                        [protocol_value(parts[(s, p)], weights[name]) for s in seeds]
                    )
                )
        return {**value, **two_factor_effects(value)}

    point = evaluate({name: np.ones(len(idx)) for name, (idx, _, _) in groups.items()})
    reps = []
    for _ in range(n_boot):
        weights = {}
        for name, (idx, _, _) in groups.items():
            draw = rng.integers(0, len(idx), len(idx))
            weights[name] = np.bincount(draw, minlength=len(idx)).astype(np.float64)
        reps.append(evaluate(weights))
    return point, pd.DataFrame(reps)


def summarize(
    point: Mapping[str, float], reps: pd.DataFrame, level: float
) -> pd.DataFrame:
    """Point estimate, percentile interval and the share of negative replicates per quantity."""
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return pd.DataFrame(
        {
            "estimate": pd.Series(point),
            "ci_low": reps.quantile(lo),
            "ci_high": reps.quantile(hi),
            "share_below_0": (reps < 0).mean(),
        }
    ).loc[list(point)]
