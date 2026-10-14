"""Unified attack taxonomy shared by all datasets.

Every dataset-specific attack label is mapped to one of the coarse groups below.
The groups define the roles used in the two-factor design:

* SEEN_GROUPS   (A0) - attack types present in training data;
* UNSEEN_GROUPS (A1) - attack types never seen during training;
* EXCLUDED_GROUPS    - ambiguous or out-of-scope attacks, kept in manifests
                       for reporting but never used in P0-P3.

CelebA-Spoof stores the spoof type, illumination and environment at indices 40, 41 and
42 of its per-image label vector (see the dataset README and paper). ``CELEBA_SPOOF_TYPES``
maps the spoof-type code to a name, ``CELEBA_TYPE_TO_GROUP`` maps the name to a group, and
``CELEBA_ILLUMINATION`` / ``CELEBA_ENVIRONMENT`` decode the condition codes, where 0 marks
live images.
"""

from __future__ import annotations

LIVE = "live"
PRINT = "print"
REPLAY = "replay"
PAPER_MASK = "paper_mask"
MASK_3D = "mask_3d"
OTHER = "other"

ALL_GROUPS = (LIVE, PRINT, REPLAY, PAPER_MASK, MASK_3D, OTHER)

SEEN_GROUPS = frozenset({PRINT, REPLAY})
UNSEEN_GROUPS = frozenset({MASK_3D})
EXCLUDED_GROUPS = frozenset({PAPER_MASK, OTHER})


def is_attack(group: str) -> bool:
    """Return True for every group except bona fide (live)."""
    return group != LIVE


def role_of_group(group: str) -> str:
    """Return 'live', 'seen', 'unseen' or 'excluded' for an attack group."""
    if group == LIVE:
        return "live"
    if group in SEEN_GROUPS:
        return "seen"
    if group in UNSEEN_GROUPS:
        return "unseen"
    return "excluded"


CELEBA_SPOOF_TYPES = {
    0: "live",
    1: "photo",
    2: "poster",
    3: "a4",
    4: "face_mask",
    5: "upper_body_mask",
    6: "region_mask",
    7: "pc",
    8: "pad",
    9: "phone",
    10: "mask_3d",
}

CELEBA_TYPE_TO_GROUP = {
    "live": LIVE,
    "photo": PRINT,
    "poster": PRINT,
    "a4": PRINT,
    "face_mask": PAPER_MASK,
    "upper_body_mask": PAPER_MASK,
    "region_mask": PAPER_MASK,
    "pc": REPLAY,
    "pad": REPLAY,
    "phone": REPLAY,
    "mask_3d": MASK_3D,
}

CELEBA_ILLUMINATION = {0: "live", 1: "normal", 2: "strong", 3: "back", 4: "dark"}
CELEBA_ENVIRONMENT = {0: "live", 1: "indoor", 2: "outdoor"}
