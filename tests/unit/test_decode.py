"""Decoding onto the product stream: every accepted format, one shape of audio out."""

from __future__ import annotations

import resource
from pathlib import Path

import numpy as np
import pytest

from voiceiso.audio.decode import (
    DECODE_BLOCK_MS,
    build_command,
    decode,
    decoded_seconds,
    iter_decoded,
)
from voiceiso.audio.probe import probe
from voiceiso.errors import CorruptInput
from voiceiso.models.base import PRODUCT_SAMPLE_RATE

#: Codec framing (mp3 padding, aac priming) moves the length by a few frames, never by seconds.
FRAME_TOLERANCE_S = 0.1


def _assert_product_stream(samples: np.ndarray) -> None:
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert np.all(np.isfinite(samples))


def _assert_length(samples: np.ndarray, seconds: float) -> None:
    expected = seconds * PRODUCT_SAMPLE_RATE
    assert abs(samples.size - expected) <= FRAME_TOLERANCE_S * PRODUCT_SAMPLE_RATE


def test_stereo_wav_downmixes_to_mono(sine48k: Path) -> None:
    samples = decode(sine48k)
    _assert_product_stream(samples)
    _assert_length(samples, 1.0)
    assert np.sqrt(np.mean(samples**2)) > 0.05


def test_mono_16k_is_resampled_to_product_rate(mono16k: Path) -> None:
    samples = decode(mono16k)
    _assert_product_stream(samples)
    _assert_length(samples, 2.0)
    assert samples.size == decoded_seconds(probe(mono16k), sample_rate=PRODUCT_SAMPLE_RATE)


def test_phone_8k_recording_is_accepted(phone_8k: Path) -> None:
    """An 8 kHz phone memo is the input the product exists for; it must survive resampling."""
    samples = decode(phone_8k)
    _assert_product_stream(samples)
    _assert_length(samples, 0.5)
    assert np.sqrt(np.mean(samples**2)) > 0.01


def test_mp3_matches_probed_duration(mp3_stereo: Path) -> None:
    info = probe(mp3_stereo)
    samples = decode(mp3_stereo)
    _assert_product_stream(samples)
    assert abs(samples.size - decoded_seconds(info)) <= FRAME_TOLERANCE_S * PRODUCT_SAMPLE_RATE


def test_m4a_aac_is_decoded(m4a_stereo: Path) -> None:
    samples = decode(m4a_stereo)
    _assert_product_stream(samples)
    _assert_length(samples, 1.0)


def test_mp4_audio_track_is_extracted(video_with_audio: Path) -> None:
    samples = decode(video_with_audio)
    _assert_product_stream(samples)
    _assert_length(samples, 1.0)
    assert np.sqrt(np.mean(samples**2)) > 0.01


def test_webm_audio_track_is_extracted(webm_with_audio: Path) -> None:
    samples = decode(webm_with_audio)
    _assert_product_stream(samples)
    _assert_length(samples, 1.0)


def test_silence_decodes_to_silence(silence_wav: Path) -> None:
    samples = decode(silence_wav)
    _assert_length(samples, 1.0)
    assert not np.any(samples)


def test_blocks_are_bounded_and_concatenate_to_the_whole(sine48k: Path) -> None:
    blocks = list(iter_decoded(sine48k, block_ms=250.0))
    assert len(blocks) >= 4
    for block in blocks:
        _assert_product_stream(block)
        assert 0 < block.size <= 0.25 * PRODUCT_SAMPLE_RATE + 1
    assert np.array_equal(np.concatenate(blocks), decode(sine48k))


def test_default_block_is_one_second() -> None:
    assert DECODE_BLOCK_MS == pytest.approx(1_000.0)


def test_command_takes_first_audio_stream_at_product_rate(sine48k: Path) -> None:
    command = build_command(sine48k)
    joined = " ".join(command)
    assert "0:a:0" in joined
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == str(PRODUCT_SAMPLE_RATE)
    assert command[-1] == "pipe:1"


def test_corrupt_input_raises(garbage_file: Path) -> None:
    with pytest.raises(CorruptInput):
        decode(garbage_file)


def test_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(CorruptInput, match="no such file"):
        decode(tmp_path / "nope.wav")


def test_ten_minutes_decode_with_flat_memory(long_mp3: Path) -> None:
    """The streaming path is the point: peak RSS must not grow with file length.

    A whole-file decode of this input is ~115 MB of float32; anything close to that in the
    iterator's peak would mean the pipeline cannot run on a phone.
    """
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    total = 0
    energy = 0.0
    for block in iter_decoded(long_mp3):
        total += block.size
        energy += float(np.sum(block**2))
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    assert abs(total - 600 * PRODUCT_SAMPLE_RATE) <= 1.0 * PRODUCT_SAMPLE_RATE
    assert energy > 0
    assert after - before < 40 * 1024 * 1024
