"""Reader for OULU-NPU: five-second smartphone videos of real accesses and attacks.

Videos live in ``Train_files``, ``Dev_files`` and ``Test_files`` (only the folders present
are read) and are named ``<phone>_<session>_<user>_<access>.avi``: six phones, three sessions
with different illumination and background, users 1-20 in train, 21-35 in dev and 36-55 in
test, and the access type 1 = real, 2/3 = print with printer 1/2, 4/5 = replay on display
1/2. Each video has a ``.txt`` file with dlib eye locations, which is not used here: all
crops come from the shared RetinaFace pipeline. OULU-NPU is test-only here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spoofshift.taxonomy import OULU_ACCESS_TYPES, OULU_TYPE_TO_GROUP

DATASET_NAME = "oulu_npu"
SPLIT_FOLDERS = {"Train_files": "train", "Dev_files": "dev", "Test_files": "test"}
SPLIT_USERS = {"train": range(1, 21), "dev": range(21, 36), "test": range(36, 56)}
FILE_PATTERN = re.compile(
    r"^(?P<phone>\d)_(?P<session>\d)_(?P<user>\d{1,2})_(?P<access>\d)\.avi$"
)


def parse_name(name: str) -> dict[str, int]:
    """Decode an OULU-NPU video name.

    Args:
        name: File name, e.g. ``1_3_36_2.avi``.

    Returns:
        ``phone``, ``session``, ``user`` and ``access`` as integers.

    Raises:
        ValueError: If the name does not follow the naming convention.
    """
    m = FILE_PATTERN.match(name)
    if m is None:
        raise ValueError(f"not an OULU-NPU video name: {name}")
    return {k: int(v) for k, v in m.groupdict().items()}


def load_videos(root: str | Path) -> tuple[pd.DataFrame, dict]:
    """List the videos of all split folders present under the dataset root.

    Args:
        root: Folder that contains ``Test_files`` and optionally the other split folders.

    Returns:
        A DataFrame with one row per video (``src_path`` relative to ``root``) and a dict
        of data-quality counters, including users outside the range of their split.

    Raises:
        ValueError: If a video name does not follow the naming convention, or no video is
            found.
    """
    root = Path(root)
    rows = []
    for folder, split in SPLIT_FOLDERS.items():
        for path in sorted((root / folder).glob("*.avi")):
            f = parse_name(path.name)
            spoof_type = OULU_ACCESS_TYPES.get(f["access"], f"unknown_{f['access']}")
            rows.append(
                {
                    "dataset": DATASET_NAME,
                    "src_path": str(path.relative_to(root)),
                    "official_split": split,
                    "subject": f"oulu_{f['user']:02d}",
                    "phone": f["phone"],
                    "session": f["session"],
                    "spoof_type": spoof_type,
                    "group": OULU_TYPE_TO_GROUP.get(spoof_type, "other"),
                    "label": int(f["access"] != 1),
                    "user": f["user"],
                }
            )
    if not rows:
        raise ValueError(f"no videos found under {root}")
    df = pd.DataFrame(rows)
    in_range = [u in SPLIT_USERS[s] for u, s in zip(df["user"], df["official_split"])]
    issues = {
        "n_videos": len(df),
        "user_outside_split": int(len(df) - sum(in_range)),
        "unknown_access": int(df["spoof_type"].str.startswith("unknown_").sum()),
    }
    return df.drop(columns="user"), issues
