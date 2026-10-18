"""Tests for the reader registry in spoofshift.data."""

from __future__ import annotations

from spoofshift.data import (
    VIDEO_READERS,
    csmad,
    hq_wmca,
    msu_mfsd,
    oulu_npu,
    replay_attack,
    threedmad,
)


def test_video_readers_registry() -> None:
    """Every video dataset is registered under its dataset name."""
    assert VIDEO_READERS == {
        "hq_wmca": hq_wmca.load_videos,
        "replay_attack": replay_attack.load_videos,
        "oulu_npu": oulu_npu.load_videos,
        "msu_mfsd": msu_mfsd.load_videos,
        "3dmad": threedmad.load_videos,
        "csmad": csmad.load_videos,
    }
