"""T3 step 3.3: htdemucs end-to-end on real weights — the only test that runs the neural stack.

Slow by nature (a 30 s clip is ~15 s of CPU at RTF ≈ 0.5 on 4 threads) and skipped when the
checkpoint is absent, because weights are a build artefact, not source (D-002/D-003). Run with:

    pytest -m slow tests/slow/test_demucs.py

What is asserted is the *contract*, not musical quality: quality is a number the harness produces
on the eval set (3.6), and a synthetic tone has no ground truth to judge a separator by. So: the
output keeps the input's length sample for sample, stays finite, is not silence, is deterministic,
and accepts a 48 kHz product-rate chunk as well as a 16 kHz phone-band one.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from voiceiso.models.base import PRODUCT_SAMPLE_RATE, run_stream

pytestmark = pytest.mark.slow


def _mix(seconds: float, sample_rate: int = PRODUCT_SAMPLE_RATE) -> np.ndarray:
    """A speech-like syllable pattern over a sustained two-note bed, at 48 kHz."""
    n = int(round(seconds * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    syllables = 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t) ** 2  # ~3 syllables/s
    harmonics = sum(
        np.sin(2 * np.pi * freq * t) / index for index, freq in enumerate((180, 360, 900, 2400), 1)
    )
    speech = 0.22 * syllables * harmonics
    bed = 0.12 * (np.sin(2 * np.pi * 110 * t) + 0.6 * np.sin(2 * np.pi * 220 * t))
    return (speech + bed).astype(np.float32)


@pytest.fixture(scope="module")
def separator():
    pytest.importorskip("torch")
    from voiceiso.models.registry import ModelUnavailable, load

    try:
        return load("htdemucs")
    except ModelUnavailable as exc:  # no weights on this machine: skip, never silently pass
        pytest.skip(str(exc))


def test_weights_match_the_recorded_hash() -> None:
    pytest.importorskip("torch")
    from voiceiso.models.registry import ModelUnavailable, get, verify_weights

    try:
        assert verify_weights(get("htdemucs"))
    except ModelUnavailable as exc:
        pytest.skip(str(exc))


def test_thirty_second_clip_processes_end_to_end(separator) -> None:
    audio = _mix(30.0)
    started = time.perf_counter()
    output = run_stream(separator, audio, PRODUCT_SAMPLE_RATE, chunk_ms=7_800)  # native segment
    elapsed = time.perf_counter() - started

    assert output.shape == audio.shape
    assert output.dtype == np.float32
    assert np.all(np.isfinite(output))
    assert float(np.sqrt(np.mean(output**2))) > 1e-4, "the vocals stem came back silent"
    rtf = elapsed / (audio.size / PRODUCT_SAMPLE_RATE)
    assert rtf < 10.0, f"htdemucs ran at RTF {rtf:.2f}, far slower than this host ever measured"


def test_a_two_second_chunk_is_deterministic(separator) -> None:
    audio = _mix(2.0)
    first = run_stream(separator, audio, PRODUCT_SAMPLE_RATE, chunk_ms=2_000)
    second = run_stream(separator, audio, PRODUCT_SAMPLE_RATE, chunk_ms=2_000)
    np.testing.assert_array_equal(first, second)


def test_the_product_chunk_size_is_accepted(separator) -> None:
    """480 ms is out of distribution (D-027) but the contract must still hold, sample-exact."""
    audio = _mix(1.5)
    output = run_stream(separator, audio, PRODUCT_SAMPLE_RATE)  # DEFAULT_CHUNK_MS
    assert output.shape == audio.shape
    assert np.all(np.isfinite(output))


def test_a_phone_band_rate_is_resampled_and_returned_at_its_own_rate(separator) -> None:
    audio = _mix(2.0, 16_000)
    output = run_stream(separator, audio, 16_000, chunk_ms=2_000)
    assert output.shape == audio.shape
    assert np.all(np.isfinite(output))
