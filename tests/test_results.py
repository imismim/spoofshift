"""Tests for spoofshift.results (the append-only run log)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from spoofshift.results import (
    RUN_COLUMNS,
    NotebookOutputs,
    log_run,
    save_figure,
    save_table,
)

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


def _scored() -> tuple[pd.DataFrame, np.ndarray]:
    """Three evaluated rows with extra columns that are not kept."""
    df = pd.DataFrame(
        {
            "crop_path": ["a.jpg", "b.jpg", "c.jpg"],
            "subject": ["s1", "s1", "s2"],
            "group": ["live", "print", "live"],
            "label": [0, 1, 0],
            "det_x1": [1.0, 2.0, 3.0],
        }
    )
    return df, np.array([-1.25, 2.5, 0.125])


def test_save_and_load_scores(tmp_path: Path) -> None:
    """Scores round-trip with the kept columns only."""
    from spoofshift.results import load_scores, save_scores, scores_file

    df, s = _scored()
    path = save_scores("M2", 0, "P0", df, s, root=tmp_path)
    assert path == scores_file("M2", 0, "P0", tmp_path)
    assert path.name == "P0.csv.gz"
    back = load_scores("M2", 0, "P0", root=tmp_path)
    assert list(back.columns) == ["crop_path", "subject", "group", "label", "score"]
    np.testing.assert_allclose(back["score"], s)


def test_save_scores_never_overwrites(tmp_path: Path) -> None:
    """Saving identical scores again is fine; different scores are refused."""
    from spoofshift.results import save_scores

    df, s = _scored()
    path = save_scores("M2", 0, "P0", df, s, root=tmp_path)
    before = path.read_bytes()
    save_scores("M2", 0, "P0", df, s, root=tmp_path)
    with pytest.raises(ValueError):
        save_scores("M2", 0, "P0", df, s + 0.5, root=tmp_path)
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        save_scores("M2", 1, "P0", df, s[:2], root=tmp_path)


def test_save_scores_round_trip_edge_cases(tmp_path: Path) -> None:
    """Large logits and empty presenters are recognised as identical on a second save."""
    from spoofshift.results import save_scores

    df = pd.DataFrame(
        {
            "crop_path": ["a", "b"],
            "subject": ["s", "s"],
            "presenter": ["", "csmad_E"],
            "group": ["live", "mask_3d"],
            "label": [0, 1],
        }
    )
    s = np.array([12.345678912345, -0.000123456789])
    save_scores("M4", 0, "P3_csmad", df, s, root=tmp_path)
    save_scores("M4", 0, "P3_csmad", df, s, root=tmp_path)


def test_save_table_writes_section_folder_and_overwrites(tmp_path: Path) -> None:
    """Tables go to <section>/tables/<name>.csv with the index and are replaced on rerun."""
    df = pd.DataFrame(
        {"acer": [0.1234567, 0.5]}, index=pd.Index(["P0", "P1"], name="p")
    )
    path = save_table(df, "analysis", "protocols", float_format="%.3f", root=tmp_path)
    assert path == tmp_path / "analysis" / "tables" / "protocols.csv"
    assert path.read_text().splitlines() == ["p,acer", "P0,0.123", "P1,0.500"]
    save_table(df.iloc[:1], "analysis", "protocols", root=tmp_path)
    assert len(pd.read_csv(path)) == 1


@pytest.mark.parametrize(
    ("section", "name"),
    [("scores", "x"), ("../up", "x"), ("analysis", "a/b"), ("analysis", ".hidden")],
)
def test_save_table_rejects_bad_names(tmp_path: Path, section: str, name: str) -> None:
    """Reserved sections and names with path parts are refused."""
    with pytest.raises(ValueError):
        save_table(pd.DataFrame({"a": [1]}), section, name, root=tmp_path)


def test_save_figure_is_reproducible(tmp_path: Path) -> None:
    """Every format is written, and saving the same figure twice gives the same bytes."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 0])
    first = save_figure(fig, "analysis", "line", formats=("pdf", "png"), root=tmp_path)
    assert [p.name for p in first] == ["line.pdf", "line.png"]
    assert all(p.parent == tmp_path / "analysis" / "figures" for p in first)
    before = [p.read_bytes() for p in first]
    save_figure(fig, "analysis", "line", formats=("pdf", "png"), root=tmp_path)
    assert [p.read_bytes() for p in first] == before
    plt.close(fig)


def test_notebook_outputs_saves_and_rounds_for_display(tmp_path: Path) -> None:
    """A table is saved with the configured format and shown rounded; figures use every format."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = {
        "float_format": "%.3f",
        "figure_formats": ["png"],
        "dpi": 50,
        "display_digits": 1,
    }
    out = NotebookOutputs("M2_mobilenet", cfg, root=tmp_path)
    shown = out.table(pd.DataFrame({"acer": [0.12345]}), "metrics")
    assert shown["acer"].iloc[0] == 0.1
    saved = tmp_path / "M2_mobilenet" / "tables" / "metrics.csv"
    assert saved.read_text().splitlines()[1] == "0,0.123"
    fig, _ = plt.subplots()
    assert out.figure(fig, "curve") == [
        tmp_path / "M2_mobilenet" / "figures" / "curve.png"
    ]
    plt.close(fig)
    with pytest.raises(ValueError):
        NotebookOutputs("scores", cfg, root=tmp_path)
