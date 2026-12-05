"""The input gate: what we accept, and the exact message when we do not."""

from __future__ import annotations

from pathlib import Path

import pytest

from voiceiso.audio.probe import AudioInfo, describe, probe
from voiceiso.errors import CorruptInput, InputNotFound, UnsupportedInput


def test_stereo_wav_metadata(sine48k: Path) -> None:
    info = probe(sine48k)
    assert isinstance(info, AudioInfo)
    assert info.sample_rate == 48_000
    assert info.channels == 2
    assert info.duration_s == pytest.approx(1.0, abs=0.01)
    # 1 s at 48 kHz: the pipeline must write this many samples (F2, timeline preserved).
    assert info.sample_count == pytest.approx(48_000, abs=480)
    assert info.has_video is False
    assert info.container.startswith("wav")


def test_mono_16k(mono16k: Path) -> None:
    info = probe(mono16k)
    assert (info.sample_rate, info.channels) == (16_000, 1)
    assert info.duration_s == pytest.approx(2.0, abs=0.02)


def test_silence_is_a_valid_input(silence_wav: Path) -> None:
    """Silence is handled by the pipeline (F7), not rejected here: a silent file is decodable."""
    info = probe(silence_wav)
    assert info.sample_count > 0


def test_mp3_codec_detected(mp3_stereo: Path) -> None:
    info = probe(mp3_stereo)
    assert info.codec == "mp3"
    assert info.container.startswith("mp3")


def test_video_with_audio(video_with_audio: Path) -> None:
    info = probe(video_with_audio)
    assert info.has_video is True
    assert info.video_codec == "h264"
    assert info.channels in (1, 2)
    assert info.duration_s > 0


def test_video_without_audio_is_unsupported(video_without_audio: Path) -> None:
    with pytest.raises(UnsupportedInput, match="no audio track"):
        probe(video_without_audio)


def test_empty_file(empty_file: Path) -> None:
    with pytest.raises(CorruptInput, match="empty"):
        probe(empty_file)


def test_garbage_file(garbage_file: Path) -> None:
    with pytest.raises(CorruptInput):
        probe(garbage_file)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputNotFound, match="no such file"):
        probe(tmp_path / "nope.wav")


def test_wrong_extension(wrong_extension: Path) -> None:
    with pytest.raises(UnsupportedInput, match="not supported"):
        probe(wrong_extension)


def test_sample_rate_too_high(audio_dir: Path) -> None:
    with pytest.raises(UnsupportedInput, match="supported range"):
        probe(audio_dir / "hi192k.wav")


def test_too_many_channels(three_channel_wav: Path) -> None:
    with pytest.raises(UnsupportedInput, match="only mono and stereo"):
        probe(three_channel_wav)


def test_describe_mentions_video(video_with_audio: Path) -> None:
    assert "remuxed" in describe(probe(video_with_audio))
