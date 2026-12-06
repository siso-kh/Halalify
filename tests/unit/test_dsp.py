"""T3 step 3.2: the DSP baseline must remove a stationary bed and must not touch speech.

The signals are synthetic so the true answer is known: a gated harmonic burst stands in for speech
(it starts, stops and has moving harmonics), and a steady sine stands in for a held music note.
The assertions are on *band energy*, which is exactly the quantity the harness reports as
attenuation, and the thresholds are set below the values measured on this implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

from voiceiso.models.base import Separator, run_stream
from voiceiso.models.dsp import DspBaseline, DspConfig

SR = 48_000
SECONDS = 6.0
TONE_HZ = 200.0


def speech_like(seconds: float = SECONDS) -> np.ndarray:
    """Gated harmonic bursts: on for ~35 % of the time, five moving partials."""
    time = np.arange(int(SR * seconds)) / SR
    gate = (np.sin(2 * np.pi * 3.0 * time) > -0.2).astype(float)
    gate = np.convolve(gate, np.ones(240) / 240, mode="same")
    carrier = sum(
        np.sin(2 * np.pi * frequency * time + phase)
        for frequency, phase in ((500, 0.0), (750, 0.7), (1_000, 1.3), (1_500, 2.1), (2_200, 0.4))
    )
    return (0.18 * gate * carrier).astype(np.float32)


def tone(seconds: float = SECONDS, amplitude: float = 0.25) -> np.ndarray:
    time = np.arange(int(SR * seconds)) / SR
    return (amplitude * np.sin(2 * np.pi * TONE_HZ * time)).astype(np.float32)


def band_db(samples: np.ndarray, low: float, high: float) -> float:
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64))) ** 2
    frequencies = np.fft.rfftfreq(len(samples), 1 / SR)
    return float(10 * np.log10(max(spectrum[(frequencies >= low) & (frequencies <= high)].sum(), 1e-20)))


def change_db(before: np.ndarray, after: np.ndarray, low: float, high: float) -> float:
    return band_db(after, low, high) - band_db(before, low, high)


def test_it_is_a_separator_with_a_recorded_configuration() -> None:
    separator = DspBaseline()
    assert isinstance(separator, Separator)
    assert separator.spec.name == "dsp-baseline"
    assert separator.spec.extra["floor_db"] == "-20"


def test_output_matches_input_length_and_is_finite() -> None:
    samples = speech_like(1.0)
    out = run_stream(DspBaseline(), samples, SR)
    assert out.shape == samples.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_silence_in_silence_out_without_nan() -> None:
    out = run_stream(DspBaseline(), np.zeros(SR, dtype=np.float32), SR)
    assert np.all(out == 0.0)


def test_a_speech_only_control_is_left_alone() -> None:
    samples = speech_like()
    out = run_stream(DspBaseline(), samples, SR)
    # Measured: −0.01 dB. The baseline must not buy music removal with speech.
    assert change_db(samples, out, 400, 2_500) == pytest.approx(0.0, abs=1.5)


def test_a_held_note_is_attenuated() -> None:
    samples = tone()
    out = run_stream(DspBaseline(), samples, SR)
    # Measured: −19.9 dB, i.e. the configured floor is reached on a stationary bed.
    assert change_db(samples, out, 150, 250) < -15.0


def test_a_bed_is_removed_while_the_speech_band_survives() -> None:
    speech = speech_like()
    mixed = speech + tone()
    out = run_stream(DspBaseline(), mixed, SR)
    # Measured: tone −16.8 dB, speech band +0.4 dB.
    assert change_db(mixed, out, 150, 250) < -12.0
    assert change_db(mixed, out, 400, 2_500) == pytest.approx(0.0, abs=1.5)


def test_reset_forgets_the_previous_stream() -> None:
    separator = DspBaseline()
    run_stream(separator, speech_like(2.0) + tone(2.0), SR)
    separator.reset()
    held = tone(2.0)
    out = run_stream(separator, held, SR, already_reset=True)
    assert change_db(held, out, 150, 250) < -15.0


def test_two_fresh_instances_are_deterministic() -> None:
    samples = speech_like(2.0) + tone(2.0)
    first = run_stream(DspBaseline(), samples, SR)
    second = run_stream(DspBaseline(), samples, SR)
    assert np.array_equal(first, second)


def test_chunk_size_does_not_change_what_the_separator_keeps() -> None:
    samples = speech_like(3.0) + tone(3.0)
    fine = run_stream(DspBaseline(), samples, SR, chunk_ms=240.0)
    coarse = run_stream(DspBaseline(), samples, SR, chunk_ms=960.0)
    # Measured spread on the bed: 15.4 dB (240 ms) vs 19.1 dB (960 ms). Both remove it; the
    # difference comes from where the history window falls, so the test pins what must hold.
    assert change_db(samples, fine, 150, 250) < -12.0
    assert change_db(samples, coarse, 150, 250) < -12.0
    assert change_db(samples, fine, 400, 2_500) == pytest.approx(
        change_db(samples, coarse, 400, 2_500), abs=1.0
    )


def test_invalid_configuration_is_refused() -> None:
    with pytest.raises(ValueError, match="percentile"):
        DspBaseline(percentile=0.0)
    with pytest.raises(ValueError, match="floor_db"):
        DspBaseline(floor_db=3.0)
    with pytest.raises(ValueError, match="hop"):
        DspBaseline(window=256, hop=512)


def test_config_is_frozen_and_named() -> None:
    config = DspConfig()
    assert config.window == 1024
    with pytest.raises(Exception):
        config.window = 2048  # type: ignore[misc]


def test_a_chunked_pass_never_amplifies_the_signal() -> None:
    """Regression found by the 3.6 benchmark: chunk edges must not be boosted by the window sum.

    With a single analysis window, the first samples of a chunk sit under a near-zero window value;
    dividing by that sum multiplied them by ~100 (peak 118 on a real music clip). The fix pads each
    chunk by `window - hop` so every real sample sees the same number of overlapping frames.
    """
    rng = np.random.default_rng(7)
    noise = (0.05 * rng.standard_normal(int(SR * 2.0))).astype(np.float32)
    output = run_stream(DspBaseline(), noise, SR)  # 480 ms chunks
    assert output.shape == noise.shape
    assert float(np.max(np.abs(output))) <= float(np.max(np.abs(noise))) * 1.02
    assert np.all(np.isfinite(output))
