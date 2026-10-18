"""Experiment results: the append-only run log and the per-sample scores.

``results/runs.csv`` has one row per (model, seed, protocol) evaluation; all tables of the
thesis are built from it. Rows are only ever appended: the file is opened in append mode,
only its header is read (to check the schema), and existing rows are never rewritten.

``results/scores/<model>/seed<seed>/<protocol>.csv.gz`` keeps the score of every evaluated
crop with its subject and group, for the subject-level bootstrap. A score file is written
once; saving it again is accepted only with identical scores, which also catches a model
that was retrained by accident.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spoofshift.config import REPO_ROOT
from spoofshift.metrics import METRIC_KEYS

RUNS_CSV = REPO_ROOT / "results" / "runs.csv"
SCORES_ROOT = REPO_ROOT / "results" / "scores"
SCORE_COLUMNS = ("crop_path", "subject", "presenter", "video", "group", "label")
SCORE_FORMAT = "%.9g"

RUN_COLUMNS = (
    "timestamp",
    "model",
    "seed",
    "protocol",
    *METRIC_KEYS,
    "apcer_by_group",
    "config",
)


def log_run(
    model: str,
    seed: int,
    protocol: str,
    metrics: dict[str, Any],
    config: dict | None = None,
    path: Path = RUNS_CSV,
) -> dict[str, Any]:
    """Append one evaluation to the run log.

    Args:
        model: Model name, e.g. ``"M1_lbp_svm"``.
        seed: Training seed.
        protocol: Protocol name, e.g. ``"P0"`` or ``"val_celeba"``.
        metrics: Output of :func:`spoofshift.metrics.pad_metrics`.
        config: Configuration of the run, stored as sorted JSON.
        path: Log file; created with a header when missing.

    Returns:
        The appended row.

    Raises:
        ValueError: If ``metrics`` has keys outside the log schema, or the existing file
            has a different header.
    """
    unknown = set(metrics) - set(METRIC_KEYS) - {"apcer_by_group"}
    if unknown:
        raise ValueError(f"metrics not in the run log schema: {sorted(unknown)}")
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "seed": seed,
        "protocol": protocol,
        **{k: metrics.get(k, "") for k in METRIC_KEYS},
        "apcer_by_group": json.dumps(metrics.get("apcer_by_group", {}), sort_keys=True),
        "config": json.dumps(config or {}, sort_keys=True, default=str),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    if not is_new:
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f))
        if tuple(header) != RUN_COLUMNS:
            raise ValueError(
                f"{path} has columns {header}, expected {list(RUN_COLUMNS)}; "
                "refusing to append"
            )
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
    return row


def scores_file(model: str, seed: int, protocol: str, root: Path = SCORES_ROOT) -> Path:
    """Path of the score file of one (model, seed, protocol) evaluation."""
    return Path(root) / model / f"seed{seed}" / f"{protocol}.csv.gz"


def save_scores(
    model: str,
    seed: int,
    protocol: str,
    df: pd.DataFrame,
    scores: np.ndarray,
    root: Path = SCORES_ROOT,
) -> Path:
    """Write the per-sample scores of one evaluation, once.

    Args:
        model: Model name as logged.
        seed: Training seed.
        protocol: Protocol name.
        df: Evaluated rows; the columns of :data:`SCORE_COLUMNS` that exist are kept.
        scores: One score per row of ``df``.
        root: Folder of the score files.

    Returns:
        The score file.

    Raises:
        ValueError: If lengths differ, or the file exists with different content.
    """
    if len(df) != len(scores):
        raise ValueError(f"{len(df)} rows but {len(scores)} scores")
    cols = [c for c in SCORE_COLUMNS if c in df.columns]
    out = (
        df[cols]
        .reset_index(drop=True)
        .assign(score=np.asarray(scores, dtype=np.float64))
    )
    path = scores_file(model, seed, protocol, root)
    text = out.to_csv(index=False, float_format=SCORE_FORMAT)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.read_csv(io.StringIO(text))
        same = (
            list(old.columns) == list(new.columns)
            and len(old) == len(new)
            and old.drop(columns="score").equals(new.drop(columns="score"))
            and np.allclose(old["score"], new["score"], rtol=1e-8, atol=0)
        )
        if not same:
            raise ValueError(
                f"{path} exists with different scores; refusing to overwrite"
            )
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write(text)
    return path


def load_scores(
    model: str, seed: int, protocol: str, root: Path = SCORES_ROOT
) -> pd.DataFrame:
    """Read the per-sample scores of one evaluation."""
    return pd.read_csv(scores_file(model, seed, protocol, root))
