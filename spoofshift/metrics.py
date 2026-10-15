"""PAD metrics (ISO/IEC 30107-3 terminology) and the decision threshold rule.

Convention: label 1 = attack, 0 = bona fide; a higher score means "more likely an attack",
and an image is classified as an attack when its score is >= the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

REFERENCE_FPR = 0.01

METRIC_KEYS = (
    "n_bona_fide",
    "n_attack",
    "threshold",
    "bpcer",
    "apcer",
    "acer",
    "hter",
    "auc",
    "eer",
    "tpr_at_fpr1",
)


def threshold_at_bpcer(bona_fide_scores: np.ndarray, bpcer: float = 0.01) -> float:
    """Threshold tau such that a fraction ``bpcer`` of bona fide scores is >= tau.

    Computed once per trained model on the source-domain validation set and frozen for
    all protocols.

    Args:
        bona_fide_scores: Validation scores of bona fide images.
        bpcer: Target bona fide rejection rate.

    Returns:
        The ``1 - bpcer`` quantile of the scores (linear interpolation).
    """
    return float(np.quantile(np.asarray(bona_fide_scores, dtype=float), 1.0 - bpcer))


def eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """Equal error rate; the threshold is chosen on the same data, so it is for reference only.

    Args:
        labels: 1 for attacks, 0 for bona fide.
        scores: Attack scores.

    Returns:
        The mean of the false positive and false negative rates at the ROC point where
        they are closest.
    """
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def pad_metrics(df: pd.DataFrame, threshold: float, score_col: str = "score") -> dict:
    """Compute PAD metrics for a frame with ``label``, ``group`` and score columns.

    APCER is computed per attack group, and the reported APCER is the worst group
    (ISO/IEC 30107-3). ACER = (APCER + BPCER) / 2 is the scalar E used in the two-factor
    design. HTER uses the APCER pooled over all attacks. ``tpr_at_fpr1`` is the share of
    attacks detected when :data:`REFERENCE_FPR` of bona fide images are rejected, with the
    threshold chosen on the same data.

    Args:
        df: One row per image.
        threshold: Frozen decision threshold.
        score_col: Name of the score column.

    Returns:
        A dict with the keys in :data:`METRIC_KEYS` plus ``apcer_by_group``; metrics that
        cannot be computed (no bona fide or no attack images) are NaN.

    Raises:
        ValueError: If any score is NaN.
    """
    y = df["label"].to_numpy()
    s = df[score_col].to_numpy(dtype=float)
    if np.isnan(s).any():
        raise ValueError(f"{int(np.isnan(s).sum())} scores are NaN")
    pred_attack = s >= threshold

    out: dict = {
        "n_bona_fide": int((y == 0).sum()),
        "n_attack": int((y == 1).sum()),
        "threshold": threshold,
    }
    out["bpcer"] = float(pred_attack[y == 0].mean()) if (y == 0).any() else np.nan

    apcer_by_group = {}
    for group, part in df[df["label"] == 1].groupby("group"):
        apcer_by_group[group] = float(
            (part[score_col].to_numpy(dtype=float) < threshold).mean()
        )
    out["apcer_by_group"] = apcer_by_group
    out["apcer"] = max(apcer_by_group.values()) if apcer_by_group else np.nan
    out["acer"] = (out["apcer"] + out["bpcer"]) / 2.0
    out["hter"] = (
        (float((~pred_attack[y == 1]).mean()) + out["bpcer"]) / 2.0
        if (y == 1).any()
        else np.nan
    )

    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, s))
        out["eer"] = eer(y, s)
        fpr, tpr, _ = roc_curve(y, s)
        out["tpr_at_fpr1"] = float(np.interp(REFERENCE_FPR, fpr, tpr))
    else:
        out["auc"] = out["eer"] = out["tpr_at_fpr1"] = np.nan
    return out
