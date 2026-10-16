"""Reader for Replay-Attack (Idiap): 1200 short webcam videos of 50 clients.

Layout: ``<split>/real/<name>.mov`` and ``<split>/attack/<fixed|hand>/<name>.mov`` for the
splits ``train``, ``devel`` and ``test``, with the names

* ``client<id>_session<n>_webcam_authenticate_<light>_<take>.mov`` for bona fide and
* ``attack_<instrument>_client<id>_session<n>_<device>_<medium>_<light>.mov`` for attacks,

where ``light`` is ``controlled`` (office light, uniform background) or ``adverse`` (daylight,
complex background), ``instrument`` is ``print``, ``mobile`` or ``highdef``, ``medium`` is
``photo`` or ``video`` and the attack support is the folder: a fixed stand or the
attacker's hand. Replay-Attack is test-only here, so all three splits are used; the
``enroll`` videos belong to the face-recognition protocol and are left out.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spoofshift.taxonomy import REPLAY_ATTACK_INSTRUMENT_TO_GROUP

DATASET_NAME = "replay_attack"
SPLITS = ("train", "devel", "test")
REAL_PATTERN = re.compile(
    r"^client(?P<client>\d{3})_session(?P<session>\d{2})_webcam_authenticate_"
    r"(?P<light>controlled|adverse)_(?P<take>\d)\.mov$"
)
ATTACK_PATTERN = re.compile(
    r"^attack_(?P<instrument>print|mobile|highdef)_client(?P<client>\d{3})_"
    r"session(?P<session>\d{2})_(?P<device>highdef|mobile)_(?P<medium>photo|video)_"
    r"(?P<light>controlled|adverse)\.mov$"
)


def parse_name(name: str) -> dict[str, str]:
    """Decode a Replay-Attack video name.

    Args:
        name: File name of a bona fide or attack video.

    Returns:
        ``client``, ``session``, ``light`` and ``instrument`` (``real`` for bona fide),
        plus ``take`` for bona fide or ``device`` and ``medium`` for attacks.

    Raises:
        ValueError: If the name matches neither pattern.
    """
    m = REAL_PATTERN.match(name)
    if m is not None:
        return {**m.groupdict(), "instrument": "real"}
    m = ATTACK_PATTERN.match(name)
    if m is not None:
        return m.groupdict()
    raise ValueError(f"not a Replay-Attack video name: {name}")


def load_videos(root: str | Path) -> tuple[pd.DataFrame, dict]:
    """List the bona fide and attack videos of all splits.

    Args:
        root: Dataset root with the ``train``, ``devel`` and ``test`` folders.

    Returns:
        A DataFrame with one row per video (``src_path`` relative to ``root``) and a dict
        of data-quality counters, including videos whose name disagrees with their folder
        (an attack in ``real`` or a bona fide video in ``attack``).

    Raises:
        ValueError: If a video name matches neither naming pattern, or no video is
            found.
    """
    root = Path(root)
    rows = []
    for split in SPLITS:
        for path in sorted((root / split).rglob("*.mov")):
            f = parse_name(path.name)
            rel = path.relative_to(root)
            is_attack = f["instrument"] != "real"
            spoof_type = f"{f['instrument']}_{f['medium']}" if is_attack else "live"
            rows.append(
                {
                    "dataset": DATASET_NAME,
                    "src_path": str(rel),
                    "official_split": split,
                    "folder": rel.parts[1],
                    "subject": f"replay_{f['client']}",
                    "session": int(f["session"]),
                    "light": f["light"],
                    "support": rel.parts[2] if is_attack else "",
                    "spoof_type": spoof_type,
                    "group": REPLAY_ATTACK_INSTRUMENT_TO_GROUP[f["instrument"]],
                    "label": int(is_attack),
                }
            )
    if not rows:
        raise ValueError(f"no videos found under {root}")
    df = pd.DataFrame(rows)
    issues = {
        "n_videos": len(df),
        "label_vs_folder_mismatch": int(
            ((df["label"] == 1) != (df["folder"] == "attack")).sum()
        ),
    }
    return df, issues
