"""Encoding: WAV is sample-exact, MP3 is frame-quantised, both land atomically."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from voiceiso.errors import CorruptInput, UnsupportedInput
from voiceiso.output import (
    DEFAULT_BIT_DEPTH,
    MP3_FRAME_SAMPLES,
    MPEG_SAMPLE_RATES,
    EncodeError,
    encode,
    inspect_output,
)
from voiceiso import output as output_module


def speech_like(seconds: float, sample_rate: int = 48_000) -> np.ndarray:
    """A modulated two-tone, not a pure sine: envelopes make clipping/rounding bugs visible."""
    n = int(round(seconds * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    carrier = np.sin(2 * np.pi * 180 * t) + 0.4 * np.sin(2 * np.pi * 450 * t)
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 3 * t)
    return (0.3 * envelope * carrier).astype(np.float32)


def mp3_frame_seconds(sample_rate: int) -> float:
    """One MPEG layer III frame in seconds."""
    return MP3_FRAME_SAMPLES / sample_rate


def test_defaults_are_wav_and_16_bit() -> None:
    assert DEFAULT_BIT_DEPTH == 16


def test_wav_keeps_the_input_rate_and_reports_16_bit(tmp_path: Path) -> None:
    source = speech_like(1.0)
    destination = encode(source, 48_000, tmp_path / "clean.wav")
    info = inspect_output(destination)
    assert info.codec.startswith("pcm_")
    assert info.sample_rate == 48_000
    assert info.channels == 1
    assert info.bits_per_sample == 16
    assert info.duration_s == pytest.approx(1.0, abs=1e-3)


def test_wav_24_bit_is_reported(tmp_path: Path) -> None:
    destination = encode(speech_like(0.5), 48_000, tmp_path / "clean24.wav", bit_depth=24)
    info = inspect_output(destination)
    assert info.bits_per_sample == 24
    assert info.codec == "pcm_s24le"
    assert info.duration_s == pytest.approx(0.5, abs=1e-3)


def test_wav_keeps_an_8_khz_phone_rate(tmp_path: Path) -> None:
    destination = encode(speech_like(0.5, 8_000), 8_000, tmp_path / "phone.wav")
    info = inspect_output(destination)
    assert info.sample_rate == 8_000
    assert info.duration_s == pytest.approx(0.5, abs=1e-3)


def test_wav_is_sample_exact(tmp_path: Path) -> None:
    source = speech_like(0.37)
    destination = encode(source, 48_000, tmp_path / "exact.wav")
    info = inspect_output(destination)
    assert round(info.duration_s * info.sample_rate) == source.size
    with wave.open(str(destination), "rb") as handle:
        assert handle.getnframes() == source.size
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 48_000
        assert handle.getnchannels() == 1


def test_wav_round_trip_preserves_the_signal(tmp_path: Path) -> None:
    source = speech_like(0.25)
    destination = encode(source, 48_000, tmp_path / "roundtrip.wav")
    with wave.open(str(destination), "rb") as handle:
        written = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    restored = written.astype(np.float32) / 32_767
    assert np.max(np.abs(restored - source)) < 1.0 / 32_767


def test_mp3_reports_codec_rate_and_bit_rate(tmp_path: Path) -> None:
    source = speech_like(1.0)
    destination = encode(source, 48_000, tmp_path / "clean.mp3")
    info = inspect_output(destination)
    assert info.codec == "mp3"
    assert info.sample_rate == 48_000
    assert info.channels == 1
    assert info.bit_rate == pytest.approx(128_000, rel=0.05)


def test_mp3_duration_is_within_one_frame_of_content_plus_encoder_delay(tmp_path: Path) -> None:
    """MP3 quantises: silence pads the last frame, LAME adds one delay frame at the start."""
    rate = 48_000
    source = speech_like(1.0, rate)
    info = inspect_output(encode(source, rate, tmp_path / "one_second.mp3"))
    frame = mp3_frame_seconds(rate)
    # Content is padded up to a whole frame, then one encoder-delay frame is prepended.
    assert abs(info.duration_s - source.size / rate) <= 2 * frame


def test_mp3_several_lengths_stay_within_two_frames(tmp_path: Path) -> None:
    rate = 48_000
    frame = mp3_frame_seconds(rate)
    for index, seconds in enumerate((0.5, 2.7, 3.0)):
        source = speech_like(seconds, rate)
        info = inspect_output(encode(source, rate, tmp_path / f"clip{index}.mp3"))
        assert abs(info.duration_s - source.size / rate) <= 2 * frame


def test_mp3_keeps_an_8_khz_phone_rate(tmp_path: Path) -> None:
    rate = 8_000
    source = speech_like(0.5, rate)
    info = inspect_output(encode(source, rate, tmp_path / "phone.mp3"))
    assert info.sample_rate == rate
    assert abs(info.duration_s - source.size / rate) <= 2 * mp3_frame_seconds(rate)


def test_mp3_rejects_a_rate_mpeg_cannot_carry(tmp_path: Path) -> None:
    assert 96_000 not in MPEG_SAMPLE_RATES
    with pytest.raises(UnsupportedInput, match="wav"):
        encode(speech_like(0.1, 96_000), 96_000, tmp_path / "unsupported.mp3")


def test_unknown_output_suffix_is_a_user_error(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedInput, match="not an output format"):
        encode(speech_like(0.1), 48_000, tmp_path / "clean.ogg")


def test_samples_are_clipped_not_wrapped(tmp_path: Path) -> None:
    loud = np.array([2.0, -2.0, 0.5], dtype=np.float32)
    destination = encode(loud, 48_000, tmp_path / "clipped.wav")
    with wave.open(str(destination), "rb") as handle:
        written = np.frombuffer(handle.readframes(3), dtype="<i2")
    assert written[0] == 32_767
    assert written[1] == -32_767


def test_stereo_samples_are_refused(tmp_path: Path) -> None:
    with pytest.raises(EncodeError, match="mono"):
        encode(np.zeros((100, 2), dtype=np.float32), 48_000, tmp_path / "stereo.wav")


def test_non_finite_samples_are_refused(tmp_path: Path) -> None:
    bad = np.array([0.0, np.nan, 0.1], dtype=np.float32)
    with pytest.raises(EncodeError, match="non-finite"):
        encode(bad, 48_000, tmp_path / "nan.wav")


def test_nothing_is_left_at_the_destination_when_encoding_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "clean.wav"

    def explode(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(output_module, "_write_wav", explode)
    with pytest.raises(RuntimeError):
        encode(speech_like(0.1), 48_000, destination)
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".part").exists()


def test_the_part_file_is_renamed_away_on_success(tmp_path: Path) -> None:
    destination = encode(speech_like(0.1), 48_000, tmp_path / "clean.wav")
    assert destination.is_file()
    assert list(tmp_path.glob("*.part")) == []


def test_inspect_output_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(CorruptInput, match="no such file"):
        inspect_output(tmp_path / "absent.wav")
