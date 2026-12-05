"""Guards the fixture factory itself — a broken fixture must not silently weaken other tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from voiceiso.audio.probe import probe


@pytest.mark.parametrize(
    ("name", "rate", "channels"),
    [("stereo48k.wav", 48_000, 2), ("mono16k.wav", 16_000, 1), ("phone8k.wav", 8_000, 1)],
)
def test_fixture_matches_request(audio_dir: Path, name: str, rate: int, channels: int) -> None:
    info = probe(audio_dir / name)
    assert (info.sample_rate, info.channels) == (rate, channels)


def test_video_fixture_has_both_streams(video_with_audio: Path) -> None:
    info = probe(video_with_audio)
    assert info.has_video and info.codec
