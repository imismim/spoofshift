"""Tests for spoofshift.evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spoofshift import evaluation as ev


def _runs() -> pd.DataFrame:
    """A run log with validation rows for two seeds and P0 for seed 0."""
    return pd.DataFrame(
        {
            "model": ["M1", "M1", "M1", "M2"],
            "seed": [0, 1, 0, 0],
            "protocol": ["val_celeba", "val_celeba", "P0", "P1"],
            "threshold": [0.5, 0.75, 0.5, 0.1],
            "acer": [0.1, 0.1, 0.2, 0.3],
        }
    )


def test_read_runs_missing_file(tmp_path: Path) -> None:
    """A missing log reads as an empty frame with the key columns."""
    out = ev.read_runs(tmp_path / "runs.csv")
    assert out.empty
    assert {"model", "seed", "protocol"} <= set(out.columns)


def test_pending_protocols() -> None:
    """Only pairs absent for this model are returned, other models are ignored."""
    out = ev.pending_protocols(_runs(), "M1", [0, 1], ["P0", "P1"])
    assert out == [(0, "P1"), (1, "P0"), (1, "P1")]
    assert ev.pending_protocols(ev.read_runs(Path("missing")), "M1", [0], ["P0"]) == [
        (0, "P0")
    ]


def test_check_threshold() -> None:
    """Equal thresholds pass; a different or missing validation row fails."""
    ev.check_threshold(_runs(), "M1", 1, 0.75 + 1e-12)
    with pytest.raises(ValueError):
        ev.check_threshold(_runs(), "M1", 1, 0.7)
    with pytest.raises(ValueError):
        ev.check_threshold(_runs(), "M1", 2, 0.5)


def test_two_factor_effects() -> None:
    """Effects follow the definitions of the design."""
    out = ev.two_factor_effects({"P0": 0.1, "P1": 0.3, "P2": 0.25, "P3": 0.6})
    assert out["attack"] == pytest.approx(0.2)
    assert out["domain"] == pytest.approx(0.15)
    assert out["interaction"] == pytest.approx(0.6 - 0.3 - 0.25 + 0.1)
    with pytest.raises(KeyError):
        ev.two_factor_effects({"P0": 0.1, "P1": 0.3, "P2": 0.25})


def test_extra_effects() -> None:
    """Extra datasets get domain effects and, with both protocols, a target attack effect."""
    acer = {"P0": 0.1, "P1": 0.3, "P2": 0.2, "P2_oulu": 0.4, "P3_3dmad": 0.5}
    out = ev.extra_effects(acer).set_index("dataset")
    assert list(out.index) == ["3dmad", "oulu"]
    assert out.loc["oulu", "domain_seen"] == pytest.approx(0.3)
    assert np.isnan(out.loc["oulu", "domain_unseen"])
    assert out.loc["3dmad", "domain_unseen"] == pytest.approx(0.2)
    assert np.isnan(out.loc["3dmad", "attack_target"])
    both = ev.extra_effects({"P0": 0.1, "P1": 0.3, "P2_x": 0.2, "P3_x": 0.6})
    assert both["attack_target"].iloc[0] == pytest.approx(0.4)


def test_effects_accept_series() -> None:
    """A row of a seed x protocol ACER table works like a dict."""
    acer = pd.Series({"P0": 0.1, "P1": 0.3, "P2": 0.2, "P3": 0.5, "P2_oulu": 0.4})
    assert ev.two_factor_effects(acer)["interaction"] == pytest.approx(0.1)
    out = ev.extra_effects(acer)
    assert list(out["dataset"]) == ["oulu"]
    assert out["domain_seen"].iloc[0] == pytest.approx(0.3)
