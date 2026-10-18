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

HQ-WMCA encodes the attack type as a two-digit ``type id`` in every file name (see the
database README). ``HQWMCA_TYPES`` maps it to a name and ``HQWMCA_TYPE_TO_GROUP`` to a group:
rigid and flexible (silicone) masks are both 3D masks, the unseen attack of P3; paper masks
and mannequins are excluded, as are the obfuscation attacks (glasses, wigs, tattoo, makeup),
which hide the attacker's identity instead of impersonating someone. ``HQWMCA_FOLDER_TYPE``
gives the type id expected for each folder of the RGB distribution.

Replay-Attack names the attack instrument in every attack file name: ``print`` (a photo
printed on paper), ``mobile`` (an iPhone screen) and ``highdef`` (an iPad screen) showing a
photo or a video. ``REPLAY_ATTACK_INSTRUMENT_TO_GROUP`` maps the instrument to a group; any
image or video shown on a screen counts as replay, as in CelebA-Spoof and HQ-WMCA.

OULU-NPU encodes the access type as the last field of every file name (see the database
README): ``OULU_ACCESS_TYPES`` maps it to a name (two printers and two displays) and
``OULU_TYPE_TO_GROUP`` to a group.

MSU-MFSD names the attack medium in every attack file name: ``printed_photo`` (an A3 print),
``ipad_video`` and ``iphone_video`` (video replay on a screen); ``MSU_ATTACK_TO_GROUP`` maps it
to a group, with ``real`` for bona fide.

3DMAD has no attack name in its files: sessions 1 and 2 are bona fide and session 3 holds
the attacks with rigid resin masks by That's My Face, the same kind of mask as HQ-WMCA rigid
masks of subtype 03. ``THREEDMAD_SESSION_TYPE`` maps the session to a type name, and
``THREEDMAD_TYPE_TO_GROUP`` the name to a group.

CSMAD attacks are all custom silicone masks, worn by a person or placed on a stand; like the
HQ-WMCA silicone masks they are ``flexible_mask``, a 3D mask. ``CSMAD_TYPE_TO_GROUP`` maps the
type name to a group.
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

HQWMCA_TYPES = {
    0: "live",
    1: "glasses",
    2: "mannequin",
    3: "print",
    4: "replay",
    5: "rigid_mask",
    6: "flexible_mask",
    7: "paper_mask",
    8: "wig",
    9: "tattoo",
    10: "makeup",
}

HQWMCA_TYPE_TO_GROUP = {
    "live": LIVE,
    "glasses": OTHER,
    "mannequin": OTHER,
    "print": PRINT,
    "replay": REPLAY,
    "rigid_mask": MASK_3D,
    "flexible_mask": MASK_3D,
    "paper_mask": PAPER_MASK,
    "wig": OTHER,
    "tattoo": OTHER,
    "makeup": OTHER,
}

HQWMCA_FOLDER_TYPE = {
    "Bonafide": 0,
    "Mannequin": 2,
    "Print": 3,
    "Replay": 4,
    "Rigidmask": 5,
    "Flexiblemask": 6,
    "Papermask": 7,
}

REPLAY_ATTACK_INSTRUMENT_TO_GROUP = {
    "real": LIVE,
    "print": PRINT,
    "mobile": REPLAY,
    "highdef": REPLAY,
}

OULU_ACCESS_TYPES = {
    1: "live",
    2: "print_1",
    3: "print_2",
    4: "replay_1",
    5: "replay_2",
}

OULU_TYPE_TO_GROUP = {
    "live": LIVE,
    "print_1": PRINT,
    "print_2": PRINT,
    "replay_1": REPLAY,
    "replay_2": REPLAY,
}

MSU_ATTACK_TO_GROUP = {
    "real": LIVE,
    "printed_photo": PRINT,
    "ipad_video": REPLAY,
    "iphone_video": REPLAY,
}

THREEDMAD_SESSION_TYPE = {1: "live", 2: "live", 3: "rigid_mask"}

THREEDMAD_TYPE_TO_GROUP = {"live": LIVE, "rigid_mask": MASK_3D}

CSMAD_TYPE_TO_GROUP = {"live": LIVE, "flexible_mask": MASK_3D}
