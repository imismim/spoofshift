"""Dataset readers: each module turns one dataset's labels into manifest rows.

``VIDEO_READERS`` maps the name of every video dataset to its ``load_videos(root)``
function, which returns one row per video and a dict of data-quality counters; the
generic test-manifest script picks the reader by this name.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from spoofshift.data import (
    csmad,
    hq_wmca,
    msu_mfsd,
    oulu_npu,
    replay_attack,
    threedmad,
)

VIDEO_READERS: dict[str, Callable[[str | Path], tuple[pd.DataFrame, dict]]] = {
    hq_wmca.DATASET_NAME: hq_wmca.load_videos,
    replay_attack.DATASET_NAME: replay_attack.load_videos,
    oulu_npu.DATASET_NAME: oulu_npu.load_videos,
    msu_mfsd.DATASET_NAME: msu_mfsd.load_videos,
    threedmad.DATASET_NAME: threedmad.load_videos,
    csmad.DATASET_NAME: csmad.load_videos,
}
