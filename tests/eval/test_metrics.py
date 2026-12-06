"""T2 step 2.2: every metric is checked against a signal whose answer is known by hand."""

from __future__ import annotations

import numpy as np
import pytest

from eval.metrics import (
    analyse,
    artifacts,
    attenuation_db,
    clipping_ratio,
    dc_offset,
    discontinuity_events,
    dropout_events,
    frame_levels_db,
    level_db,
    level_change_db,
    preservation_db,
    rtf,
)

SR = 16_000


def tone(seconds: float = 2.0, *, amplitude: float = 0.1, frequency: float = 440.0) -> np.ndarray:
    count = int(seconds * SR)
    return (amplitude * np.sin(2 * np.pi * frequency * np.arange(count) / SR)).astype(np.float32)


def mute(samples: np.ndarray, start_s: float, end_s: float) -> np.ndarray:
    result = np.array(samples, copy=True)
    result[int(start_s * SR) : int(end_s * SR)] = 0.0
    return result


def test_level_of_a_sine_is_its_rms_in_dbfs() -> None:
    # A sine of amplitude 0.5 has RMS 0.5/sqrt(2) = -9.03 dBFS; frames must agree with it.
    assert level_db(tone(1.0, amplitude=0.5)) == pytest.approx(-9.03, abs=0.02)
    assert frame_levels_db(tone(1.0, amplitude=0.5), SR).mean() == pytest.approx(-9.03, abs=0.02)


def test_digital_silence_is_floored_not_minus_infinity() -> None:
    quiet = np.zeros(SR, dtype=np.float32)
    assert level_db(quiet) == -120.0
    assert frame_levels_db(quiet, SR).tolist() == [-120.0] * 100


def test_passthrough_measures_zero_everywhere() -> None:
    source = tone()
    metrics = analyse(source, source.copy(), SR)
    assert metrics.length_equal
    assert metrics.level_change_db == 0.0
    assert metrics.attenuation_db == 0.0
    assert metrics.preservation_db == 0.0
    assert metrics.artifacts.clipped_samples == 0
    assert metrics.artifacts.dropouts == 0
    assert metrics.artifacts.discontinuities == 0
    assert metrics.artifacts.dc_offset == pytest.approx(0.0, abs=1e-7)


def test_a_known_minus_twelve_db_gain_measures_as_minus_twelve() -> None:
    source = tone()
    quieter = source * np.float32(10 ** (-12.0 / 20.0))
    assert attenuation_db(source, quieter) == pytest.approx(12.0, abs=1e-3)
    assert preservation_db(source, quieter) == pytest.approx(-12.0, abs=1e-3)
    assert level_change_db(source, quieter) == pytest.approx(-12.0, abs=1e-3)


def test_a_half_second_hole_in_speech_is_one_dropout() -> None:
    source = tone(2.0)
    holed = mute(source, 0.5, 1.0)
    count, longest = dropout_events(source, holed, SR)
    assert count == 1
    assert longest == pytest.approx(0.5, abs=0.02)


def test_a_short_dip_is_not_a_dropout() -> None:
    # 30 ms is shorter than a natural stop consonant; it must not be counted as a cut.
    source = tone(2.0)
    assert dropout_events(source, mute(source, 0.5, 0.53), SR) == (0, 0.0)


def test_a_hole_where_the_input_was_quiet_is_not_a_dropout() -> None:
    # Below -45 dBFS nobody is talking, so silence in the output is not a missing word.
    source = tone(2.0, amplitude=0.004)  # ~-48 dBFS
    assert dropout_events(source, mute(source, 0.5, 1.0), SR) == (0, 0.0)


def test_two_separate_holes_are_two_events() -> None:
    source = tone(3.0)
    holed = mute(mute(source, 0.2, 0.5), 1.5, 2.0)
    count, longest = dropout_events(source, holed, SR)
    assert (count, longest) == (2, 0.5)


def test_a_splice_only_in_the_output_is_a_discontinuity() -> None:
    source = tone(2.0)
    spliced = np.concatenate([source[: SR], np.zeros(SR, dtype=np.float32)])
    assert discontinuity_events(source, spliced, SR) >= 1


def test_a_jump_the_input_already_had_is_not_counted() -> None:
    # Onset of the tone exists in both: nothing was introduced by the separator.
    source = np.concatenate([np.zeros(SR, dtype=np.float32), tone(1.0)])
    assert discontinuity_events(source, source.copy(), SR) == 0


def test_clipping_and_dc_offset_are_measurable() -> None:
    clipped = np.array([0.5, 1.0, -1.0, 0.5], dtype=np.float32)
    assert clipping_ratio(clipped) == 0.5
    bias = np.full(SR, 0.1, dtype=np.float32)
    assert dc_offset(bias) == pytest.approx(0.1, abs=1e-6)


def test_artifacts_report_nothing_for_a_clean_passthrough() -> None:
    source = tone()
    result = artifacts(source, source.copy(), SR)
    assert not result.any
    assert result.peak == pytest.approx(0.1, abs=1e-6)


def test_rtf_is_wall_time_over_audio_time() -> None:
    assert rtf(1.5, 3.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        rtf(1.0, 0.0)


def test_analyse_flags_a_changed_timeline() -> None:
    source = tone(2.0)
    truncated = source[:-100]
    metrics = analyse(source, truncated, SR)
    assert not metrics.length_equal
    assert metrics.samples_out == metrics.samples_in - 100
