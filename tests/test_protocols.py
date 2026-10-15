"""Tests for spoofshift.protocols."""

from __future__ import annotations

import pandas as pd
import pytest

from spoofshift.protocols import check_protocol_groups, paired_protocols

PAIR = {"P0": ["print", "replay"], "P1": ["mask_3d"]}


def _test_manifest() -> pd.DataFrame:
    """Live, print, replay, mask_3d and paper_mask rows."""
    groups = ["live", "print", "live", "mask_3d", "replay", "paper_mask", "live"]
    return pd.DataFrame(
        {
            "src_path": [f"{i}.jpg" for i in range(len(groups))],
            "group": groups,
            "label": [0 if g == "live" else 1 for g in groups],
            "status": ["ok"] * len(groups),
        }
    )


def test_paired_protocols_share_bona_fide() -> None:
    """Both protocols contain the same bona fide rows and only their attack groups."""
    out = paired_protocols(_test_manifest(), PAIR)
    bona = [set(p.loc[p["label"] == 0, "src_path"]) for p in out.values()]
    assert bona[0] == bona[1] == {"0.jpg", "2.jpg", "6.jpg"}
    assert set(out["P0"].loc[out["P0"]["label"] == 1, "group"]) == {"print", "replay"}
    assert set(out["P1"].loc[out["P1"]["label"] == 1, "group"]) == {"mask_3d"}
    assert "paper_mask" not in set(pd.concat(out.values())["group"])
    assert set(out["P1"]["protocol"]) == {"P1"}
    assert list(out["P0"]["src_path"]) == ["0.jpg", "2.jpg", "6.jpg", "1.jpg", "4.jpg"]


@pytest.mark.parametrize(
    "protocols",
    [
        {"P0": ["print", "paper_mask"]},
        {"P0": ["live"]},
        {"P0": ["print", "mask_3d"]},
        {"P0": ["print"], "P1": ["print"]},
        {"P0": []},
    ],
)
def test_check_protocol_groups_rejects(protocols: dict[str, list[str]]) -> None:
    """Excluded, bona fide, mixed, repeated and empty group lists are rejected."""
    with pytest.raises(ValueError):
        check_protocol_groups(protocols)


def test_paired_protocols_rejects_inconsistent_labels() -> None:
    """A live row labelled as attack breaks the bona fide definition."""
    df = _test_manifest()
    df.loc[0, "label"] = 1
    with pytest.raises(ValueError):
        paired_protocols(df, PAIR)


def test_paired_protocols_rejects_missing_attacks() -> None:
    """A protocol without any of its attack rows is an error."""
    df = _test_manifest()
    with pytest.raises(ValueError):
        paired_protocols(df[df["group"] != "mask_3d"], PAIR)
