"""Step 4.4: the gate ducks music smoothly, never mutes, and never invents audio in silence.

The interesting assertions are arithmetic: a passage 15 dB under the threshold at Balanced must
lose exactly the floor (-12 dB), an open gate must leave samples untouched, and the gain curve may
not move faster than the stated limit. The high-pass is checked by frequency, not by eye.
"""

from __future__ import annotations

import numpy as np
import pytest

from voiceiso.postprocess import (
    FLOOR_DBFS,
    GATE_HOP_MS,
    MAX_GAIN_SLOPE_DB_PER_MS,
    PostProcessError,
    apply_gate,
    frame_levels_db,
    gain_curve_db,
    highpass,
    postprocess,
)
from voiceiso.presets import PRESETS, get_preset

SR = 48_000


def tone(freq: float, seconds: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def dbfs(samples: np.ndarray) -> float:
    power = np.mean(np.asarray(samples, dtype=np.float64) ** 2)
    return float(10.0 * np.log10(max(power, 1e-24)))


def gain_db(before: np.ndarray, after: np.ndarray) -> float:
    return dbfs(after) - dbfs(before)


# --- silence (F7) ---------------------------------------------------------------------------


def test_silence_stays_bit_exact_silence() -> None:
    silence = np.zeros(SR, dtype=np.float32)
    for processed in (
        apply_gate(silence, SR, threshold_db=-35.0, floor_db=-12.0),
        highpass(silence, SR, 80.0),
        postprocess(silence, SR, "balanced"),
    ):
        assert processed.dtype == np.float32
        assert processed.size == silence.size
        assert np.array_equal(processed, silence), "silence must not gain a noise floor"


def test_a_very_quiet_signal_is_not_boosted() -> None:
    rng = np.random.default_rng(3)
    quiet = (1e-4 * rng.standard_normal(SR)).astype(np.float32)  # about -80 dBFS
    output = postprocess(quiet, SR, "balanced")
    assert gain_db(quiet, output) <= 0.2, "the gate is a downward expander, never a compressor"
    assert np.any(output), "the floor is a floor: a quiet passage is not muted"


# --- the gate ------------------------------------------------------------------------------


def test_an_open_gate_leaves_the_signal_untouched() -> None:
    """Above the threshold the gain is exactly 0 dB, so the samples pass through unchanged."""
    speech = tone(220.0, 0.5, amplitude=0.25)  # -15 dBFS, well above Balanced's -35
    output = apply_gate(speech, SR, threshold_db=-35.0, floor_db=-12.0)
    assert np.array_equal(output, speech)


def test_a_passage_below_the_threshold_loses_exactly_the_floor() -> None:
    quiet = tone(220.0, 0.5, amplitude=0.0056)  # about -51 dBFS, below Balanced's -35
    output = apply_gate(quiet, SR, threshold_db=-35.0, floor_db=-12.0)
    assert gain_db(quiet, output) == pytest.approx(-12.0, abs=0.05)


@pytest.mark.parametrize("level", ["gentle", "balanced", "strict"])
def test_the_preset_floor_is_what_is_applied(level: str) -> None:
    preset = get_preset(level)
    quiet = tone(220.0, 0.5, amplitude=0.0056)
    output = apply_gate(quiet, SR, threshold_db=preset.gate_threshold, floor_db=preset.min_gain)
    assert gain_db(quiet, output) == pytest.approx(preset.min_gain, abs=0.05)


def test_the_floor_never_becomes_a_mute() -> None:
    quiet = tone(220.0, 0.5, amplitude=1e-3)
    output = apply_gate(quiet, SR, threshold_db=-20.0, floor_db=-24.0)
    assert np.any(output)
    assert gain_db(quiet, output) == pytest.approx(-24.0, abs=0.05)


def test_the_gain_curve_never_steps_more_than_the_limit() -> None:
    """A loud passage followed by a quiet one: the duck must arrive through the ramp."""
    loud = tone(220.0, 1.0, amplitude=0.25)
    quiet = tone(220.0, 1.0, amplitude=0.002)
    audio = np.concatenate([loud, quiet])
    gains, _ = gain_curve_db(audio, SR, threshold_db=-35.0, floor_db=-12.0)

    steps = np.abs(np.diff(gains))
    limit = MAX_GAIN_SLOPE_DB_PER_MS * 5.0  # one hop is 5 ms
    assert steps.size > 0
    assert steps.max() <= limit + 1e-6
    assert steps.max() <= 3.0, "the task's 5 ms bound"
    # And it does move: the quiet half ends at the floor rather than staying open.
    assert gains[-1] == pytest.approx(-12.0, abs=0.1)


def test_a_single_sample_click_does_not_slam_the_gate() -> None:
    """Chatter protection: the curve moves at the limit, it does not snap per frame."""
    audio = tone(220.0, 0.3, amplitude=0.002)
    audio[2000:2010] = 0.9  # a click far above the threshold
    gains, _ = gain_curve_db(audio, SR, threshold_db=-35.0, floor_db=-12.0)
    close_step = MAX_GAIN_SLOPE_DB_PER_MS * GATE_HOP_MS
    assert np.abs(np.diff(gains)).max() <= close_step + 1e-6


def test_frame_levels_measure_power_not_peak() -> None:
    levels, centres = frame_levels_db(tone(1000.0, 0.5, amplitude=0.5), SR, frame_ms=20, hop_ms=5)
    assert levels.size == centres.size
    assert np.all(np.abs(levels - -9.03) < 0.2), "a 0.5 sine is -9 dBFS RMS"


def test_frame_levels_of_silence_sit_on_the_floor() -> None:
    levels, _ = frame_levels_db(np.zeros(SR, dtype=np.float32), SR, frame_ms=20, hop_ms=5)
    assert np.all(levels == pytest.approx(FLOOR_DBFS))


def test_frame_levels_cover_buffers_shorter_than_one_frame() -> None:
    levels, centres = frame_levels_db(tone(440.0, 0.005), SR, frame_ms=20, hop_ms=5)
    assert levels.size == 1
    assert centres.size == 1


def test_the_gate_rejects_parameters_it_cannot_mean() -> None:
    audio = tone(220.0, 0.1)
    with pytest.raises(PostProcessError, match="attenuation"):
        apply_gate(audio, SR, threshold_db=-35.0, floor_db=3.0)
    with pytest.raises(PostProcessError, match="positive"):
        apply_gate(audio, SR, threshold_db=-35.0, floor_db=-6.0, max_slope_db_per_ms=0.0)
    with pytest.raises(PostProcessError, match="mono"):
        apply_gate(np.zeros((2, 10), dtype=np.float32), SR, threshold_db=-35.0, floor_db=-6.0)


# --- the high-pass -------------------------------------------------------------------------


def test_highpass_cuts_rumble_and_leaves_speech_alone() -> None:
    rumble = tone(60.0, 0.5)
    speech = tone(1_000.0, 0.5)
    rumble_out = highpass(rumble, SR, 80.0)
    speech_out = highpass(speech, SR, 80.0)
    assert gain_db(rumble, rumble_out) < -3.0, "2nd-order Butterworth at 0.75 fc is well down"
    assert abs(gain_db(speech, speech_out)) < 0.5


def test_highpass_removes_a_dc_offset() -> None:
    offset = np.full(SR, 0.3, dtype=np.float32)
    assert abs(float(np.mean(highpass(offset, SR, 80.0)))) < 1e-4


def test_highpass_of_silence_is_silence() -> None:
    silence = np.zeros(1000, dtype=np.float32)
    assert np.array_equal(highpass(silence, SR, 120.0), silence)


def test_highpass_can_be_switched_off() -> None:
    audio = tone(60.0, 0.2)
    assert np.array_equal(highpass(audio, SR, 0.0), audio)
    with pytest.raises(PostProcessError, match="mono"):
        highpass(np.zeros((2, 8), dtype=np.float32), SR, 80.0)


def test_a_higher_cutoff_cuts_more_rumble() -> None:
    rumble = tone(60.0, 0.5)
    gentle = gain_db(rumble, highpass(rumble, SR, PRESETS["gentle"].highpass_hz))
    strict = gain_db(rumble, highpass(rumble, SR, PRESETS["strict"].highpass_hz))
    assert strict < gentle


# --- the whole chain -----------------------------------------------------------------------


@pytest.mark.parametrize("level", ["gentle", "balanced", "strict"])
def test_postprocess_preserves_length_and_dtype(level: str) -> None:
    audio = tone(300.0, 0.8, amplitude=0.2)[: 33_607]  # odd length, on purpose
    output = postprocess(audio, SR, level)
    assert output.dtype == np.float32
    assert output.size == audio.size == 33_607
    assert np.all(np.isfinite(output))


def test_postprocess_takes_a_preset_name_or_object() -> None:
    audio = tone(300.0, 0.2, amplitude=0.2)
    by_name = postprocess(audio, SR, "strict")
    by_object = postprocess(audio, SR, get_preset("strict"))
    assert np.array_equal(by_name, by_object)


def test_an_open_gate_plus_highpass_is_a_highpass() -> None:
    """With the gate open the chain must reduce to its filter — no hidden gain."""
    speech = tone(1_000.0, 0.5, amplitude=0.25)
    chained = postprocess(speech, SR, "balanced")
    filtered = highpass(speech, SR, PRESETS["balanced"].highpass_hz)
    assert np.allclose(chained, filtered, atol=1e-6)
