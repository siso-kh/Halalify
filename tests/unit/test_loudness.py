"""Step 4.5: measure loudness the way BS.1770 says, then hold the output to it.

The calibration tests matter more than the match tests: if the measurement is wrong, "within
±1 LU" is a true statement about a wrong number. A full-scale 1 kHz sine reads 0 LUFS in the
standard, so a -20 dBFS one must read -20, and the 48 kHz coefficients must be the published ones
rather than something close enough.
"""

from __future__ import annotations

import numpy as np
import pytest

from voiceiso.loudness import (
    K_WEIGHTING_48K,
    LoudnessError,
    integrated_lufs,
    k_weight,
    k_weighting_coefficients,
    loudness_gain_db,
    match_loudness,
)

SR = 48_000


def sine(freq: float, seconds: float = 2.0, amplitude: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def speech_like(seconds: float = 4.0, seed: int = 0) -> np.ndarray:
    """Syllabic speech-like audio: a 120 Hz voice, harmonics, a 4 Hz envelope and short pauses.

    Loudness is gated, so the test signal has to contain both speech and gaps — a steady tone
    would pass a broken gate implementation.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR), dtype=np.float64) / SR
    voice = sum(
        0.25 / (n**1.2) * np.sin(2 * np.pi * 120.0 * n * t + 0.3 * n)
        for n in range(1, 9)
    )
    syllables = 0.5 * (1.0 + np.sin(2 * np.pi * 4.0 * t - np.pi / 2))
    pauses = np.where((t % 1.4) < 0.25, 0.0, 1.0)  # a gap every 1.4 s
    breath = 0.002 * rng.standard_normal(t.size)
    return (0.35 * voice * syllables * pauses + breath).astype(np.float32)


# --- calibration ---------------------------------------------------------------------------


def test_full_scale_sine_reads_minus_three_lufs() -> None:
    """BS.1770's calibration: a 0 dBFS sine has 0.5 mean square and +0.7 dB of K-weighting, so
    it reads ≈ -3 LUFS, not 0. Getting this number right is the check that the offset and the
    filter are both applied."""
    assert integrated_lufs(sine(1_000.0, amplitude=1.0), SR) == pytest.approx(-3.0, abs=0.1)


def test_level_scales_linearly_in_lufs() -> None:
    """Ten dB quieter is ten LU quieter: the measurement is a level, not a scale."""
    loud = integrated_lufs(sine(1_000.0, amplitude=0.5), SR)
    quiet = integrated_lufs(sine(1_000.0, amplitude=0.5 * 10 ** (-10 / 20)), SR)
    assert loud == pytest.approx(quiet + 10.0, abs=0.05)


def test_the_48k_coefficients_are_the_published_ones() -> None:
    stages = k_weighting_coefficients(SR)
    assert len(stages) == 2
    for (b, a), (expected_b, expected_a) in zip(stages, K_WEIGHTING_48K):
        assert np.allclose(b, expected_b, atol=1e-12)
        assert np.allclose(a, expected_a, atol=1e-12)


def test_other_rates_are_designed_and_close_to_the_reference_rate() -> None:
    """At 44.1 kHz the filter is derived, not copied, but must describe the same curve."""
    for stage_48k, stage_44k in zip(
        k_weighting_coefficients(48_000), k_weighting_coefficients(44_100)
    ):
        b48, a48 = stage_48k
        b44, a44 = stage_44k
        for freq in (100.0, 1_000.0, 6_000.0):
            z48 = np.exp(-2j * np.pi * freq / 48_000)
            z44 = np.exp(-2j * np.pi * freq / 44_100)
            h48 = (b48[0] + b48[1] * z48 + b48[2] * z48**2) / (
                a48[0] + a48[1] * z48 + a48[2] * z48**2
            )
            h44 = (b44[0] + b44[1] * z44 + b44[2] * z44**2) / (
                a44[0] + a44[1] * z44 + a44[2] * z44**2
            )
            assert abs(20 * np.log10(abs(h44)) - 20 * np.log10(abs(h48))) < 1.0


def test_low_frequencies_are_weighted_down() -> None:
    """The K-weighting exists to stop bass from dominating the measurement."""
    rumble = integrated_lufs(sine(40.0, amplitude=0.1), SR)
    voice = integrated_lufs(sine(1_000.0, amplitude=0.1), SR)
    assert rumble < voice - 2.0


def test_loudness_is_measured_on_a_two_second_clip() -> None:
    assert np.isfinite(integrated_lufs(speech_like(2.0), SR))


# --- gating --------------------------------------------------------------------------------


def test_digital_silence_has_no_loudness() -> None:
    assert integrated_lufs(np.zeros(SR * 2, dtype=np.float32), SR) == float("-inf")


def test_a_short_clip_under_one_block_still_measures() -> None:
    short = sine(1_000.0, seconds=0.05, amplitude=0.5)
    assert np.isfinite(integrated_lufs(short, SR))


def test_gaps_lower_the_integrated_loudness_only_a_little() -> None:
    """The absolute gate throws away the silence instead of averaging it in as quiet speech."""
    tone = sine(1_000.0, seconds=2.0, amplitude=0.2)
    with_gaps = np.concatenate([tone, np.zeros(SR, dtype=np.float32)])
    assert integrated_lufs(with_gaps, SR) == pytest.approx(
        integrated_lufs(tone, SR), abs=0.6
    )


def test_k_weight_preserves_length_and_rejects_stereo() -> None:
    audio = speech_like(1.0)
    weighted = k_weight(audio, SR)
    assert weighted.size == audio.size
    with pytest.raises(LoudnessError, match="mono"):
        k_weight(np.zeros((2, 100), dtype=np.float32), SR)
    with pytest.raises(LoudnessError, match="8 kHz"):
        k_weighting_coefficients(4_000)


# --- matching ------------------------------------------------------------------------------


def test_a_ten_db_quieter_copy_is_brought_back() -> None:
    reference = speech_like(3.0)
    quiet = (reference * 10 ** (-10 / 20)).astype(np.float32)
    matched = match_loudness(reference, quiet, SR)
    assert integrated_lufs(matched, SR) - integrated_lufs(reference, SR) == pytest.approx(
        0.0, abs=0.1
    )


@pytest.mark.parametrize("shift_db", [-12.0, -6.0, 3.0, 6.0])
def test_speech_like_output_lands_within_one_lu(shift_db: float) -> None:
    """The task's bar: ±1 LU, checked on syllabic audio with gaps, not on a steady tone."""
    reference = speech_like(4.0, seed=1)
    shifted = (reference * 10 ** (shift_db / 20)).astype(np.float32)
    matched = match_loudness(reference, shifted, SR)
    assert integrated_lufs(matched, SR) == pytest.approx(
        integrated_lufs(reference, SR), abs=1.0
    )


def test_matching_a_separated_stem_restores_the_input_level() -> None:
    """What the pipeline actually does: the separator's output is quieter, the mix is not."""
    original = speech_like(3.0, seed=2)
    stem = (original * 0.35).astype(np.float32)  # a stem that lost 9 dB to the separation
    restored = match_loudness(original, stem, SR)
    assert integrated_lufs(restored, SR) == pytest.approx(integrated_lufs(original, SR), abs=0.2)


def test_gain_report_matches_what_is_applied() -> None:
    reference = speech_like(2.0)
    quiet = (reference * 0.25).astype(np.float32)
    expected = loudness_gain_db(reference, quiet, SR)
    matched = match_loudness(reference, quiet, SR)
    assert loudness_gain_db(reference, quiet, SR) == pytest.approx(expected)
    assert np.max(np.abs(matched / np.where(quiet == 0, 1, quiet))) == pytest.approx(
        10 ** (expected / 20), rel=1e-4
    )


def test_silence_is_left_alone() -> None:
    reference = speech_like(1.0)
    silence = np.zeros(SR, dtype=np.float32)
    assert np.array_equal(match_loudness(reference, silence, SR), silence)
    assert np.array_equal(match_loudness(silence, reference, SR), reference)


def test_a_short_clip_is_still_matched() -> None:
    reference = speech_like(2.0)
    short = speech_like(0.9)[: 12_345]
    matched = match_loudness(reference, short, SR)
    assert matched.size == short.size


def test_the_correction_is_bounded() -> None:
    # A steady tone, so the gate keeps the same blocks at either level and the only variable is
    # the bounded correction (gated loudness is scale-invariant except at gate boundaries).
    reference = sine(1_000.0, seconds=2.0, amplitude=0.5)
    tiny = (reference * 1e-2).astype(np.float32)  # 40 dB down, still above the -70 LUFS gate
    matched = match_loudness(reference, tiny, SR, limit_db=6.0)
    # `loudness_gain_db(a, b)` is what b still needs to reach a, so the applied +6 dB reads as -6.
    assert loudness_gain_db(tiny, matched, SR) == pytest.approx(-6.0, abs=0.05)


def test_a_boost_can_be_capped_while_a_cut_stays_free() -> None:
    """D-029: restoring a level is allowed in small amounts; undoing the removal is not.

    On a file whose music was removed, the match would otherwise lift the residue back to the
    input's level and the exported file would sound as loud as the original.
    """
    reference = sine(1_000.0, seconds=2.0, amplitude=0.5)
    quiet = (reference * 10 ** (-20 / 20)).astype(np.float32)
    capped = match_loudness(reference, quiet, SR, boost_limit_db=6.0)
    # 20 dB down, at most 6 given back: the copy is still 6 dB below where it was in the file.
    assert loudness_gain_db(quiet, capped, SR) == pytest.approx(-6.0, abs=0.1)

    loud = (reference * 10 ** (10 / 20)).astype(np.float32)
    cut = match_loudness(reference, loud, SR, boost_limit_db=6.0)
    assert loudness_gain_db(loud, cut, SR) == pytest.approx(10.0, abs=0.1)


def test_a_peak_ceiling_can_trade_loudness_for_headroom() -> None:
    reference = sine(1_000.0, amplitude=0.9)
    loud = (reference * 0.2).astype(np.float32)
    matched = match_loudness(reference, loud, SR, peak_ceiling=0.99)
    assert np.max(np.abs(matched)) <= 0.99 + 1e-6


def test_matching_preserves_length_dtype_and_shape() -> None:
    reference = speech_like(2.0)
    audio = speech_like(1.0)[: 22_221]
    matched = match_loudness(reference, audio, SR)
    assert matched.dtype == np.float32
    assert matched.size == 22_221
    assert np.all(np.isfinite(matched))
    with pytest.raises(LoudnessError, match="mono"):
        match_loudness(reference, np.zeros((2, 8), dtype=np.float32), SR)
