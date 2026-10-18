"""Reader for CSMAD (Custom Silicone Mask Attack Dataset, Idiap).

Recordings are HDF5 files with colour, depth and infrared streams; only the colour stream
(``data/sr300/color``, one 1920x1080 frame per dataset) is used here. Layout and names:

* ``bonafide/<person>/<person>_gen[glasses]_i<light>_<n>.h5``: 14 people (A-N), four
  lighting conditions, some also recorded wearing glasses;
* ``attack/WEAR/<mask>/<wearer>_atk_<mask><take>_i<light>_<n>.h5``: a silicone mask of
  person A-F worn by another participant;
* ``attack/STAND/<mask>/Mask_atk_<mask><take>_i<light>_<n>.h5``: the same masks on a stand.

The subject is the identity shown to the camera: the person for bona fide, the person the
mask depicts for attacks (as for HQ-WMCA). The ``.JPG`` photos next to the recordings are not
used. CSMAD is test-only here.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from spoofshift.taxonomy import CSMAD_TYPE_TO_GROUP

DATASET_NAME = "csmad"
BONA_PATTERN = re.compile(
    r"^(?P<person>[A-Z])_gen(?P<glasses>glasses)?_i(?P<light>\d)_(?P<n>\d{3})\.h5$"
)
ATTACK_PATTERN = re.compile(
    r"^(?P<presenter>[A-Z]|Mask)_atk_(?P<mask>[A-Z])(?P<take>\d)_i(?P<light>\d)_"
    r"(?P<n>\d{3})\.h5$"
)


def parse_name(name: str) -> dict[str, str]:
    """Decode a CSMAD recording name.

    Args:
        name: File name of a bona fide or attack recording.

    Returns:
        ``identity`` (person shown), ``presenter`` (``""`` for bona fide, ``Mask`` for a
        stand), ``light``, ``glasses`` (``"1"`` or ``"0"``) and ``kind`` (``live`` or
        ``flexible_mask``).

    Raises:
        ValueError: If the name matches neither pattern.
    """
    m = BONA_PATTERN.match(name)
    if m is not None:
        return {
            "identity": m["person"],
            "presenter": "",
            "light": m["light"],
            "glasses": "1" if m["glasses"] else "0",
            "kind": "live",
        }
    m = ATTACK_PATTERN.match(name)
    if m is not None:
        return {
            "identity": m["mask"],
            "presenter": m["presenter"],
            "light": m["light"],
            "glasses": "0",
            "kind": "flexible_mask",
        }
    raise ValueError(f"not a CSMAD recording name: {name}")


def load_videos(root: str | Path) -> tuple[pd.DataFrame, dict]:
    """List all recordings under ``bonafide`` and ``attack``.

    Args:
        root: Dataset root with the ``bonafide`` and ``attack`` folders.

    Returns:
        A DataFrame with one row per recording (``src_path`` relative to ``root``) and a
        dict of data-quality counters: recordings whose label disagrees with their top
        folder, whose identity disagrees with their identity folder, or whose presenter
        disagrees with the support (``Mask`` must be on a stand).

    Raises:
        ValueError: If a name matches neither pattern, or no recording is found.
    """
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*.h5")):
        rel = path.relative_to(root)
        f = parse_name(path.name)
        is_attack = f["kind"] != "live"
        support = rel.parts[1].lower() if rel.parts[0] == "attack" else ""
        rows.append(
            {
                "dataset": DATASET_NAME,
                "src_path": str(rel),
                "top": rel.parts[0],
                "identity_folder": rel.parts[-2],
                "subject": f"csmad_{f['identity']}",
                "presenter": f"csmad_{f['presenter']}" if f["presenter"] else "",
                "support": support,
                "light": int(f["light"]),
                "glasses": int(f["glasses"]),
                "spoof_type": f["kind"],
                "group": CSMAD_TYPE_TO_GROUP[f["kind"]],
                "label": int(is_attack),
            }
        )
    if not rows:
        raise ValueError(f"no recordings found under {root}")
    df = pd.DataFrame(rows)
    identity = df["subject"].str.removeprefix("csmad_")
    on_stand = df["presenter"] == "csmad_Mask"
    issues = {
        "n_videos": len(df),
        "label_vs_folder_mismatch": int(
            ((df["label"] == 1) != (df["top"] == "attack")).sum()
        ),
        "identity_vs_folder_mismatch": int((identity != df["identity_folder"]).sum()),
        "presenter_vs_support_mismatch": int(
            (df["label"].eq(1) & (on_stand != (df["support"] == "stand"))).sum()
        ),
    }
    return df.drop(columns=["top", "identity_folder"]), issues
