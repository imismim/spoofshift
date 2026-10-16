"""Tests for the reader registry in spoofshift.data."""

from __future__ import annotations

from spoofshift.data import VIDEO_READERS, hq_wmca, replay_attack


def test_video_readers_registry() -> None:
    """Every video dataset is registered under its dataset name."""
    assert VIDEO_READERS == {
        "hq_wmca": hq_wmca.load_videos,
        "replay_attack": replay_attack.load_videos,
    }
