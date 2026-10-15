"""Append-only experiment log: results/runs.csv, one row per (model, seed, protocol) evaluation.

All tables and plots of the thesis are built from this file. Rows are only ever appended:
the file is opened in append mode, only its header is read (to check the schema), and
existing rows are never rewritten.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from spoofshift.config import REPO_ROOT
from spoofshift.metrics import METRIC_KEYS

RUNS_CSV = REPO_ROOT / "results" / "runs.csv"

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
