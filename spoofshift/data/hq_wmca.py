"""Reader for the HQ-WMCA RGB distribution (colour videos, one file per presentation).

File names follow the database README:
``<site>_<session>_<client>_<presenter>_<type>_<subtype>_<pai>-<trial>.mov``, e.g.
``1_02_0109_0001_06_01_016-5b5f2377.mov`` is a flexible mask with identity 109 presented
by participant 1 in session 2. ``client`` is the identity shown to the camera (the
participant for bona fide, the PAI identity for attacks) and is used as the subject;
``presenter`` is the participant holding the attack, ``0000`` for bona fide and for attacks
on a stand. The two recordings of one presentation differ only in the random ``trial`` id.
Sessions differ in illumination: office light, office light with a halogen lamp, and two
LED spot lights. HQ-WMCA is test-only here, so the official train/dev/eval split is unused.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spoofshift.taxonomy import HQWMCA_FOLDER_TYPE, HQWMCA_TYPE_TO_GROUP, HQWMCA_TYPES

DATASET_NAME = "hq_wmca"
FILE_PATTERN = re.compile(
    r"^(?P<site>\d)_(?P<session>\d{2})_(?P<client>\d{4})_(?P<presenter>\d{4})_"
    r"(?P<type>\d{2})_(?P<subtype>\d{2})_(?P<pai>\d{3})-(?P<trial>[0-9a-f]{8})\.mov$"
)


def parse_name(name: str) -> dict[str, str]:
    """Split an HQ-WMCA file name into its fields.

    Args:
        name: File name, e.g. ``1_01_0035_0000_00_00_000-241b2419.mov``.

    Returns:
        The fields ``site``, ``session``, ``client``, ``presenter``, ``type``, ``subtype``,
        ``pai`` and ``trial`` as strings.

    Raises:
        ValueError: If the name does not follow the naming convention.
    """
    m = FILE_PATTERN.match(name)
    if m is None:
        raise ValueError(f"not an HQ-WMCA file name: {name}")
    return m.groupdict()


def load_videos(root: str | Path) -> tuple[pd.DataFrame, dict]:
    """List all presentation videos under the dataset root.

    Args:
        root: Folder that contains ``Bonafide`` and ``Impersonation``.

    Returns:
        A DataFrame with one row per video (``src_path`` is relative to ``root``) and a dict
        of data-quality counters, including videos whose type id does not match their folder.

    Raises:
        ValueError: If a file name does not follow the naming convention, or no
            video is found.
    """
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*.mov")):
        f = parse_name(path.name)
        type_id = int(f["type"])
        spoof_type = HQWMCA_TYPES.get(type_id, f"unknown_{type_id}")
        rows.append(
            {
                "dataset": DATASET_NAME,
                "src_path": str(path.relative_to(root)),
                "folder": path.parent.name,
                "subject": f"hqwmca_{f['client']}",
                "presenter": f"hqwmca_{f['presenter']}",
                "session": int(f["session"]),
                "type_id": type_id,
                "subtype_id": int(f["subtype"]),
                "pai_id": int(f["pai"]),
                "trial": f["trial"],
                "spoof_type": spoof_type,
                "group": HQWMCA_TYPE_TO_GROUP.get(spoof_type, "other"),
                "label": int(type_id != 0),
            }
        )
    if not rows:
        raise ValueError(f"no videos found under {root}")
    df = pd.DataFrame(rows)
    expected = df["folder"].map(HQWMCA_FOLDER_TYPE)
    issues = {
        "n_videos": len(df),
        "unknown_folder": int(expected.isna().sum()),
        "folder_type_mismatch": int(
            (expected.notna() & (expected != df["type_id"])).sum()
        ),
        "unknown_type": int(df["spoof_type"].str.startswith("unknown_").sum()),
    }
    return df, issues
