"""Reader for MSU-MFSD: 280 videos of 35 clients, one scenario (``scene01``).

Every client has a bona fide video and three attacks (an A3 printed photo, a video replayed
on an iPad and on an iPhone), each captured by a laptop camera (640x480, ProRes ``.mov``)
and by an Android phone (720x480, MPEG-4 ``.mp4``). Names follow the database README:

* ``real_client<id>_<camera>_SD_scene01.<ext>`` in ``scene01/real`` and
* ``attack_client<id>_<camera>_SD_<attack>_scene01.<ext>`` in ``scene01/attack``.

Some Android videos are stored upside down with a rotation flag; OpenCV applies the flag
when decoding. ``train_sub_list.txt`` and ``test_sub_list.txt`` give the official split by
client, kept as ``official_split``; MSU-MFSD is test-only here, so both are used. The
``.face`` files with PittPatt detections are not used: all crops come from RetinaFace.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spoofshift.taxonomy import MSU_ATTACK_TO_GROUP

DATASET_NAME = "msu_mfsd"
VIDEO_SUFFIXES = (".mov", ".mp4")
SPLIT_LISTS = {"train": "train_sub_list.txt", "test": "test_sub_list.txt"}
FILE_PATTERN = re.compile(
    r"^(?:real|attack)_client(?P<client>\d{3})_(?P<camera>android|laptop)_SD_"
    r"(?:(?P<attack>ipad_video|iphone_video|printed_photo)_)?scene01\.(?:mov|mp4)$"
)


def parse_name(name: str) -> dict[str, str]:
    """Decode an MSU-MFSD video name.

    Args:
        name: File name of a bona fide or attack video.

    Returns:
        ``client``, ``camera`` and ``attack`` (``real`` for bona fide).

    Raises:
        ValueError: If the name does not follow the naming convention, or its prefix
            disagrees with the presence of an attack type.
    """
    m = FILE_PATTERN.match(name)
    if m is None:
        raise ValueError(f"not an MSU-MFSD video name: {name}")
    attack = m["attack"] or "real"
    if name.startswith("attack_") != (attack != "real"):
        raise ValueError(f"inconsistent MSU-MFSD video name: {name}")
    return {"client": m["client"], "camera": m["camera"], "attack": attack}


def read_split(root: Path) -> dict[str, str]:
    """Official split of every client id from the two subject lists (empty if missing)."""
    split = {}
    for name, file in SPLIT_LISTS.items():
        path = root / file
        if path.is_file():
            for line in path.read_text().split():
                split[f"{int(line):03d}"] = name
    return split


def load_videos(root: str | Path) -> tuple[pd.DataFrame, dict]:
    """List the bona fide and attack videos of ``scene01``.

    Args:
        root: Dataset root with ``scene01`` and the subject lists.

    Returns:
        A DataFrame with one row per video (``src_path`` relative to ``root``) and a dict
        of data-quality counters, including videos whose name disagrees with their folder
        and clients missing from both subject lists.

    Raises:
        ValueError: If a video name does not follow the naming convention, or no video is
            found.
    """
    root = Path(root)
    split = read_split(root)
    rows = []
    for folder in ("real", "attack"):
        for path in sorted((root / "scene01" / folder).iterdir()):
            if path.suffix not in VIDEO_SUFFIXES:
                continue
            f = parse_name(path.name)
            is_attack = f["attack"] != "real"
            rows.append(
                {
                    "dataset": DATASET_NAME,
                    "src_path": str(path.relative_to(root)),
                    "folder": folder,
                    "official_split": split.get(f["client"], ""),
                    "subject": f"msu_{f['client']}",
                    "camera": f["camera"],
                    "spoof_type": f["attack"] if is_attack else "live",
                    "group": MSU_ATTACK_TO_GROUP[f["attack"]],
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
        "client_without_split": int((df["official_split"] == "").sum()),
    }
    return df, issues
