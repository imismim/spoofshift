"""Experiment results: the append-only run log and the per-sample scores.

``results/runs.csv`` has one row per (model, seed, protocol) evaluation; all tables of the
thesis are built from it. Rows are only ever appended: the file is opened in append mode,
only its header is read (to check the schema), and existing rows are never rewritten.

``results/scores/<model>/seed<seed>/<protocol>.csv.gz`` keeps the score of every evaluated
crop with its subject and group, for the subject-level bootstrap. A score file is written
once; saving it again is accepted only with identical scores, which also catches a model
that was retrained by accident.

``results/<section>/tables/<name>.csv`` and ``results/<section>/figures/<name>.<format>`` hold
the tables and figures a notebook derives from the run log and the scores, one section per
notebook (for example ``analysis``). Unlike the run log they are rebuilt and overwritten on
every run; figures are saved without timestamps so that an unchanged figure gives an
unchanged file.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from spoofshift.config import REPO_ROOT
from spoofshift.metrics import METRIC_KEYS

RUNS_CSV = REPO_ROOT / "results" / "runs.csv"
SCORES_ROOT = REPO_ROOT / "results" / "scores"
RESULTS_ROOT = REPO_ROOT / "results"
RESERVED_SECTIONS = ("scores",)
NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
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


def output_dir(section: str, kind: str, root: Path = RESULTS_ROOT) -> Path:
    """Folder ``<root>/<section>/<kind>`` of a notebook's derived outputs, created if needed.

    Args:
        section: Notebook section, e.g. ``"analysis"`` or a model name.
        kind: ``"tables"`` or ``"figures"``.
        root: Results folder.

    Returns:
        The folder.

    Raises:
        ValueError: If the section is reserved or not a plain name, or the kind is unknown.
    """
    if kind not in ("tables", "figures"):
        raise ValueError(f"unknown output kind: {kind}")
    if section in RESERVED_SECTIONS or not NAME_PATTERN.fullmatch(section):
        raise ValueError(f"invalid results section: {section!r}")
    path = Path(root) / section / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def _check_name(name: str) -> None:
    """Reject file names that are empty, hidden or contain a path separator."""
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"invalid output name: {name!r}")


def save_table(
    df: pd.DataFrame,
    section: str,
    name: str,
    float_format: str | None = None,
    root: Path = RESULTS_ROOT,
) -> Path:
    """Write a derived table to ``<root>/<section>/tables/<name>.csv``, replacing it.

    Args:
        df: The table; its index is written as well.
        section: Notebook section.
        name: File name without extension.
        float_format: Format of floats, e.g. ``"%.4f"``; full precision when omitted.
        root: Results folder.

    Returns:
        The written file.
    """
    _check_name(name)
    path = output_dir(section, "tables", root) / f"{name}.csv"
    df.to_csv(path, float_format=float_format)
    return path


def save_figure(
    fig: Any,
    section: str,
    name: str,
    formats: tuple[str, ...] | list[str] = ("pdf", "png"),
    dpi: float | None = None,
    root: Path = RESULTS_ROOT,
) -> list[Path]:
    """Write a matplotlib figure to ``<root>/<section>/figures/<name>.<format>``.

    PDF and PNG files are written without creation dates or software tags, so re-running a
    notebook does not change an unchanged figure.

    Args:
        fig: A ``matplotlib.figure.Figure``.
        section: Notebook section.
        name: File name without extension.
        formats: Output formats, e.g. ``("pdf", "png")``.
        dpi: Resolution of raster formats; matplotlib's default when omitted.
        root: Results folder.

    Returns:
        The written files, one per format.
    """
    _check_name(name)
    folder = output_dir(section, "figures", root)
    stripped = {
        "pdf": {"CreationDate": None, "Producer": None, "Creator": None},
        "png": {"Software": None},
        "svg": {"Date": None, "Creator": None},
    }
    paths = []
    for fmt in formats:
        path = folder / f"{name}.{fmt}"
        fig.savefig(
            path,
            format=fmt,
            dpi=dpi,
            bbox_inches="tight",
            metadata=stripped.get(fmt),
        )
        paths.append(path)
    return paths


class NotebookOutputs:
    """Tables and figures of one notebook section, saved in the formats of the outputs config.

    A notebook creates one instance and wraps each displayed table or figure with it, so every
    result it shows is also kept as a file under ``results/<section>/``.

    Args:
        section: Notebook section, e.g. ``"analysis"`` or a model name.
        config: Contents of ``configs/outputs.yaml``: ``float_format``, ``figure_formats``,
            ``dpi`` and ``display_digits``.
        root: Results folder.
    """

    def __init__(
        self, section: str, config: dict[str, Any], root: Path = RESULTS_ROOT
    ) -> None:
        if section in RESERVED_SECTIONS or not NAME_PATTERN.fullmatch(section):
            raise ValueError(f"invalid results section: {section!r}")
        self.section = section
        self.config = dict(config)
        self.root = Path(root)

    def table(self, df: pd.DataFrame, name: str) -> pd.DataFrame:
        """Save a table and return it rounded to ``display_digits`` for display."""
        save_table(
            df,
            self.section,
            name,
            float_format=self.config["float_format"],
            root=self.root,
        )
        return df.round(self.config["display_digits"])

    def figure(self, fig: Any, name: str) -> list[Path]:
        """Save a figure in every configured format."""
        return save_figure(
            fig,
            self.section,
            name,
            formats=self.config["figure_formats"],
            dpi=self.config["dpi"],
            root=self.root,
        )
