"""Step 4.9: an A/B file that changes the sound, not the volume, at the same words."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from voiceiso.audio.decode import decode
from voiceiso.compare import CompareError, alternating, compare
from voiceiso.errors import UnsupportedInput

SR = 48_000


def _sine(
    path: Path, seconds: float, amplitude: float, *, frequency: float = 440.0, invert: bool = False
) -> Path:
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float64) / SR
    signal = amplitude * np.sin(2 * np.pi * frequency * t)
    if invert:
        signal = -signal
    pcm = np.round(np.clip(signal, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())
    return path


def _segment_rms(audio: np.ndarray, segment: int) -> list[float]:
    return [
        float(np.sqrt(np.mean(audio[start : start + segment] ** 2)))
        for start in range(0, audio.size, segment)
    ]


def test_the_ab_file_alternates_the_two_sides_from_the_same_offset(tmp_path) -> None:
    before = _sine(tmp_path / "a.wav", 2.0, 0.3)
    after = _sine(tmp_path / "b.wav", 2.0, 0.3, invert=True)
    ab = tmp_path / "ab.wav"

    result = compare(before, after, output=ab, segment_s=0.5)

    assert ab.is_file()
    assert result.ab_path == ab
    mixed = decode(ab)
    assert mixed.size == 4 * SR  # 2 s, two sides, 0.5 s each: eight segments
    rms = _segment_rms(mixed, SR // 2)
    assert len(rms) == 8
    assert np.allclose(rms, rms[0], rtol=0.05), "every segment must be equally loud"

    # Alternation: the second side is the inverted signal, so consecutive segments differ in sign.
    segment = SR // 2
    signs = [np.sign(np.dot(mixed[start : start + segment], np.sin(
        2 * np.pi * 440.0 * np.arange(segment) / SR
    ))) for start in range(0, mixed.size, segment)]
    assert signs == [1, -1] * 4


def test_the_second_side_is_level_matched_to_the_first(tmp_path) -> None:
    before = _sine(tmp_path / "a.wav", 1.0, 0.3)
    after = _sine(tmp_path / "b.wav", 1.0, 0.05)  # 15.6 dB quieter
    ab = tmp_path / "ab.wav"

    result = compare(before, after, output=ab, segment_s=0.25)

    assert result.loudness_delta_lu == pytest.approx(-15.56, abs=0.2)
    rms = _segment_rms(decode(ab), SR // 4)
    assert np.allclose(rms, 0.3 / np.sqrt(2), rtol=0.06), (
        "a quieter B must be lifted to A's level, or the comparison is really about volume"
    )


def test_a_length_mismatch_is_reported_and_the_ab_file_stays_aligned(tmp_path) -> None:
    before = _sine(tmp_path / "a.wav", 2.0, 0.3)
    after = _sine(tmp_path / "b.wav", 1.5, 0.3)
    ab = tmp_path / "ab.wav"

    result = compare(before, after, output=ab, segment_s=1.0)

    assert result.duration_delta_s == pytest.approx(-0.5, abs=1e-3)
    assert result.durations_match is False
    assert result.as_dict()["durations_match"] is False
    # Both sides stop at the shorter file: 2 × 1.5 s, so no A segment lacks a B.
    assert decode(ab).size == 3 * SR


def test_matching_lengths_are_reported_as_matching(tmp_path) -> None:
    before = _sine(tmp_path / "a.wav", 1.0, 0.3)
    after = _sine(tmp_path / "b.wav", 1.0, 0.3)
    result = compare(before, after)
    assert result.durations_match is True
    assert result.ab_path is None and result.ab_sample_count == 0


def test_a_bad_segment_or_destination_is_refused(tmp_path) -> None:
    before = _sine(tmp_path / "a.wav", 1.0, 0.3)
    after = _sine(tmp_path / "b.wav", 1.0, 0.3)
    with pytest.raises(CompareError, match="segment"):
        compare(before, after, output=tmp_path / "ab.wav", segment_s=0)
    with pytest.raises(UnsupportedInput, match="not an output format"):
        compare(before, after, output=tmp_path / "ab.txt")


def test_alternating_rejects_stereo(tmp_path) -> None:
    with pytest.raises(CompareError, match="mono"):
        alternating(np.zeros((2, 8), np.float32), np.zeros((2, 8), np.float32), SR)
