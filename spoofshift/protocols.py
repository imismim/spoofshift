"""Paired evaluation protocols built from one cropped test manifest.

A pair shares one bona fide set and differs only in the attacks: P0 / P1 in the source
domain (seen attacks / 3D masks) and P2 / P3 in the target domain. Because the bona fide
rows are identical, BPCER is identical inside a pair, and the attack effect is measured
on the attack side only.
"""

from __future__ import annotations

import pandas as pd

from spoofshift.taxonomy import EXCLUDED_GROUPS, LIVE, SEEN_GROUPS, UNSEEN_GROUPS


def check_protocol_groups(protocols: dict[str, list[str]]) -> None:
    """Validate the attack groups of a protocol pair.

    Each protocol must use only seen groups or only unseen groups, never an excluded
    group or the bona fide group, and two protocols must not share a group.

    Args:
        protocols: Attack groups by protocol name.

    Raises:
        ValueError: If any of the rules is broken.
    """
    seen_so_far: set[str] = set()
    for name, groups in protocols.items():
        gs = set(groups)
        if not gs:
            raise ValueError(f"{name}: no attack groups")
        if gs & (EXCLUDED_GROUPS | {LIVE}):
            raise ValueError(
                f"{name}: forbidden groups {sorted(gs & (EXCLUDED_GROUPS | {LIVE}))}"
            )
        if not (gs <= SEEN_GROUPS or gs <= UNSEEN_GROUPS):
            raise ValueError(
                f"{name}: mixes seen and unseen attack groups {sorted(gs)}"
            )
        if gs & seen_so_far:
            raise ValueError(f"{name}: groups {sorted(gs & seen_so_far)} used twice")
        seen_so_far |= gs


def paired_protocols(
    df: pd.DataFrame, protocols: dict[str, list[str]]
) -> dict[str, pd.DataFrame]:
    """Split a test manifest into protocols that share its bona fide rows.

    Args:
        df: Test manifest with ``src_path``, ``label`` and ``group`` columns.
        protocols: Attack groups by protocol name, e.g. ``{"P0": ["print", "replay"],
            "P1": ["mask_3d"]}``.

    Returns:
        One manifest per protocol: all bona fide rows followed by the protocol's attack
        rows, each in the order of ``df``, with a ``protocol`` column.

    Raises:
        ValueError: If the groups are invalid (see :func:`check_protocol_groups`), the
            bona fide rows are not exactly the ``live`` group, or a protocol has no
            bona fide or no attack rows.
    """
    check_protocol_groups(protocols)
    bona = df[df["label"] == 0]
    if bona.empty:
        raise ValueError("no bona fide rows")
    if (
        set(bona["group"]) != {LIVE}
        or (df.loc[df["label"] == 1, "group"] == LIVE).any()
    ):
        raise ValueError("bona fide rows must be exactly the live group")
    out = {}
    for name, groups in protocols.items():
        attacks = df[df["group"].isin(groups)]
        if attacks.empty:
            raise ValueError(f"{name}: no rows of groups {groups}")
        out[name] = (
            pd.concat([bona, attacks]).assign(protocol=name).reset_index(drop=True)
        )
    return out
