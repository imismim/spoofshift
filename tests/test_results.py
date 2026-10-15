"""Tests for spoofshift.results (the append-only run log)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from spoofshift.results import RUN_COLUMNS, log_run

METRICS = {
    "n_bona_fide": 10,
    "n_attack": 6,
    "threshold": 0.5,
    "bpcer": 0.1,
    "apcer": 0.5,
    "acer": 0.3,
    "hter": 0.2,
    "auc": 0.9,
    "eer": 0.15,
    "tpr_at_fpr1": np.nan,
    "apcer_by_group": {"replay": 0.5, "print": 0.25},
}


def _rows(path: Path) -> list[dict]:
    """Read the log back as dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_log_run_creates_file_with_header(tmp_path: Path) -> None:
    """The first call writes the header and one row with JSON fields."""
    path = tmp_path / "results" / "runs.csv"
    log_run("M1", 0, "P0", METRICS, {"C": 1.0}, path=path)
    with open(path, newline="", encoding="utf-8") as f:
        assert tuple(next(csv.reader(f))) == RUN_COLUMNS
    (row,) = _rows(path)
    assert row["model"] == "M1"
    assert row["seed"] == "0"
    assert row["acer"] == "0.3"
    assert json.loads(row["apcer_by_group"]) == {"print": 0.25, "replay": 0.5}
    assert json.loads(row["config"]) == {"C": 1.0}


def test_log_run_appends_without_touching_old_rows(tmp_path: Path) -> None:
    """Earlier bytes of the file stay exactly as they were."""
    path = tmp_path / "runs.csv"
    log_run("M1", 0, "P0", METRICS, path=path)
    before = path.read_bytes()
    log_run("M1", 1, "P1", METRICS, path=path)
    after = path.read_bytes()
    assert after.startswith(before)
    assert [r["seed"] for r in _rows(path)] == ["0", "1"]


def test_log_run_rejects_unknown_metric(tmp_path: Path) -> None:
    """A metric outside the schema would need a new column, so it is refused."""
    with pytest.raises(ValueError):
        log_run("M1", 0, "P0", {**METRICS, "new": 1.0}, path=tmp_path / "runs.csv")


def test_log_run_rejects_other_header(tmp_path: Path) -> None:
    """A file with a different header is not appended to."""
    path = tmp_path / "runs.csv"
    path.write_text("timestamp,model\n2026-01-01,M0\n")
    with pytest.raises(ValueError):
        log_run("M1", 0, "P0", METRICS, path=path)
    assert path.read_text() == "timestamp,model\n2026-01-01,M0\n"


def test_log_run_serialises_numpy_in_config(tmp_path: Path) -> None:
    """Numpy values in the config do not break the JSON dump."""
    path = tmp_path / "runs.csv"
    log_run("M1", 0, "P0", METRICS, {"C": np.int64(5)}, path=path)
    assert json.loads(_rows(path)[0]["config"]) == {"C": "5"}
