"""Tests for spoofshift.taxonomy."""

from __future__ import annotations

import pytest

from spoofshift import taxonomy as tx


@pytest.mark.parametrize(
    ("group", "role"),
    [
        (tx.LIVE, "live"),
        (tx.PRINT, "seen"),
        (tx.REPLAY, "seen"),
        (tx.MASK_3D, "unseen"),
        (tx.PAPER_MASK, "excluded"),
        (tx.OTHER, "excluded"),
    ],
)
def test_role_of_group(group: str, role: str) -> None:
    """Each group maps to its role in the two-factor design."""
    assert tx.role_of_group(group) == role


def test_is_attack() -> None:
    """Only the live group is bona fide."""
    assert not tx.is_attack(tx.LIVE)
    assert all(tx.is_attack(g) for g in tx.ALL_GROUPS if g != tx.LIVE)


def test_role_sets_are_disjoint_and_cover_attacks() -> None:
    """Seen, unseen and excluded groups partition the attack groups."""
    assert not (tx.SEEN_GROUPS & tx.UNSEEN_GROUPS)
    assert not (tx.SEEN_GROUPS & tx.EXCLUDED_GROUPS)
    assert not (tx.UNSEEN_GROUPS & tx.EXCLUDED_GROUPS)
    attacks = {g for g in tx.ALL_GROUPS if g != tx.LIVE}
    assert tx.SEEN_GROUPS | tx.UNSEEN_GROUPS | tx.EXCLUDED_GROUPS == attacks


def test_every_celeba_type_has_a_group() -> None:
    """Every CelebA-Spoof spoof type maps to a known group."""
    for name in tx.CELEBA_SPOOF_TYPES.values():
        assert tx.CELEBA_TYPE_TO_GROUP[name] in tx.ALL_GROUPS


def test_celeba_groups_match_the_design() -> None:
    """Paper masks are excluded and 3D masks are the unseen attack."""
    assert tx.CELEBA_SPOOF_TYPES[0] == "live"
    assert tx.CELEBA_TYPE_TO_GROUP["mask_3d"] == tx.MASK_3D
    paper = {"face_mask", "upper_body_mask", "region_mask"}
    assert {tx.CELEBA_TYPE_TO_GROUP[t] for t in paper} == {tx.PAPER_MASK}
