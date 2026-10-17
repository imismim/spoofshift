"""Reader for 3DMAD (3D Mask Attack Database, Idiap): Kinect recordings of 17 people.

Every person has 3 sessions x 5 videos of 300 frames, stored as ``Data/<subject>_<session>_
<video>.hdf5`` with a 640x480 RGB stream (``Color_Data``), an 11-bit depth stream and eye
positions. Sessions 1 and 2 are bona fide, about two weeks apart; session 3 holds the attacks,
in which one operator wears a rigid mask of the person. The subject is the person shown to
the camera, so the attacks share subjects with the bona fide videos. The README's split into
7 / 5 / 5 identities lists no ids and is not used: 3DMAD is test-only here. The depth stream
is used later to validate the pseudo-depth targets.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spoofshift.taxonomy import THREEDMAD_SESSION_TYPE, THREEDMAD_TYPE_TO_GROUP

DATASET_NAME = "3dmad"
FILE_PATTERN = re.compile(
    r"^(?P<subject>\d{2})_(?P<session>\d{2})_(?P<video>\d{2})\.hdf5$"
)


def parse_name(name: str) -> dict[str, int]:
    """Decode a 3DMAD file name such as ``01_03_05.hdf5``.

    Returns:
        ``subject``, ``session`` and ``video`` as integers.

    Raises:
        ValueError: If the name does not follow the naming convention.
    """
    m = FILE_PATTERN.match(name)
    if m is None:
        raise ValueError(f"not a 3DMAD file name: {name}")
    return {k: int(v) for k, v in m.groupdict().items()}


def load_videos(root: str | Path) -> tuple[pd.DataFrame, dict]:
    """List all recordings under ``<root>/Data``.

    Args:
        root: Dataset root with the ``Data`` folder.

    Returns:
        A DataFrame with one row per recording (``src_path`` relative to ``root``) and a
        dict of data-quality counters, including recordings of unknown sessions.

    Raises:
        ValueError: If a file name does not follow the naming convention, or no
            recording is found.
    """
    root = Path(root)
    rows = []
    for path in sorted((root / "Data").glob("*.hdf5")):
        f = parse_name(path.name)
        spoof_type = THREEDMAD_SESSION_TYPE.get(f["session"], f"unknown_{f['session']}")
        rows.append(
            {
                "dataset": DATASET_NAME,
                "src_path": str(path.relative_to(root)),
                "subject": f"3dmad_{f['subject']:02d}",
                "session": f["session"],
                "spoof_type": spoof_type,
                "group": THREEDMAD_TYPE_TO_GROUP.get(spoof_type, "other"),
                "label": int(spoof_type != "live"),
            }
        )
    if not rows:
        raise ValueError(f"no recordings found under {root}")
    df = pd.DataFrame(rows)
    issues = {
        "n_videos": len(df),
        "unknown_session": int(df["spoof_type"].str.startswith("unknown_").sum()),
    }
    return df, issues
