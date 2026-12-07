"""Step 4.3: the separator runs per preset, and the blend lands where the table says.

The gains are checked arithmetically, not by ear: an identity separator must be inaudible, a
destructive one must attenuate by exactly `1 - blend`, and a 6 dB separator must move the level by
`blend * 6 dB` because the rest of the original track is still there.
"""

from __future__ import annotations

import numpy as np
import pytest

from voiceiso.errors import UnknownPreset
from voiceiso.models.base import DEFAULT_CHUNK_MS, PRODUCT_SAMPLE_RATE, SeparatorSpec
from voiceiso.pipeline import BlendError, SeparationStage, blend, separate_and_blend
from voiceiso.presets import (
    DEFAULT_PRESET,
    POST_FILTER_HZ,
    PRESET_ORDER,
    PRESET_VERSION,
    PRESETS,
    Preset,
    get_preset,
    presets,
)
from voiceiso.audio.chunker import ChunkGrid

SR = PRODUCT_SAMPLE_RATE


def signal(seconds: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.2 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def db(value: float) -> float:
    return 20.0 * np.log10(max(value, 1e-12))


def rms_db(samples: np.ndarray) -> float:
    return float(db(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2))))


def gain_db(before: np.ndarray, after: np.ndarray) -> float:
    return rms_db(after) - rms_db(before)


# --- the preset table (D-005) -------------------------------------------------------------


def test_three_levels_in_display_order() -> None:
    assert PRESET_ORDER == ("gentle", "balanced", "strict")
    assert [preset.name for preset in presets()] == list(PRESET_ORDER)
    assert isinstance(PRESET_VERSION, int)


def test_each_level_is_stricter_than_the_last() -> None:
    levels = presets()
    assert [p.blend for p in levels] == sorted(p.blend for p in levels)
    assert all(a.blend < b.blend for a, b in zip(levels, levels[1:]))
    assert [p.music_only_attenuation_target for p in levels] == sorted(
        p.music_only_attenuation_target for p in levels
    )
    # A lower threshold counts quieter material as residual music; a lower floor allows deeper cuts.
    assert all(a.gate_threshold > b.gate_threshold for a, b in zip(levels, levels[1:]))
    assert all(a.min_gain > b.min_gain for a, b in zip(levels, levels[1:]))


def test_levels_meet_the_section_four_targets_they_promise() -> None:
    """Balanced ≥ 20 dB and Strict ≥ 30 dB are the §4 attenuation targets; the table must agree."""
    assert PRESETS["balanced"].music_only_attenuation_target >= 20.0
    assert PRESETS["strict"].music_only_attenuation_target >= 30.0
    assert 0.0 < PRESETS["gentle"].music_only_attenuation_target < 20.0


def test_post_filters_resolve_to_cutoffs() -> None:
    for preset in presets():
        assert preset.post_filter in POST_FILTER_HZ
        assert preset.highpass_hz == POST_FILTER_HZ[preset.post_filter]
    assert PRESETS["strict"].highpass_hz > PRESETS["balanced"].highpass_hz


def test_unknown_level_lists_the_alternatives() -> None:
    with pytest.raises(UnknownPreset, match="gentle, balanced, strict"):
        get_preset("aggressive")


def test_preset_rejects_values_it_cannot_mean() -> None:
    with pytest.raises(ValueError, match="blend"):
        Preset("broken", 1.5, -35.0, -12.0, "hp80", 20.0)
    with pytest.raises(ValueError, match="post_filter"):
        Preset("broken", 0.5, -35.0, -12.0, "lp80", 20.0)
    with pytest.raises(ValueError, match="min_gain"):
        Preset("broken", 0.5, -35.0, 3.0, "hp80", 20.0)


def test_default_level_is_balanced() -> None:
    assert DEFAULT_PRESET == "balanced"


# --- blend ---------------------------------------------------------------------------------


def test_blend_endpoints_are_exact() -> None:
    original = signal()
    isolated = FakeSeparatorForBlend(different=True).apply(original)
    assert np.array_equal(blend(original, isolated, 0.0), original)
    assert np.array_equal(blend(original, isolated, 1.0), isolated)


def test_blend_is_the_stated_linear_mix() -> None:
    original = signal(0.5)
    isolated = (original * 0.5).astype(np.float32)
    mixed = blend(original, isolated, 0.6)
    expected = original * (1.0 - 0.6) + isolated * 0.6
    assert np.allclose(mixed, expected, atol=1e-6)
    assert gain_db(original, mixed) == pytest.approx(db(1.0 - 0.3), abs=0.01)


def test_blend_rejects_mismatched_lengths_and_impossible_amounts() -> None:
    with pytest.raises(BlendError, match="same length"):
        blend(np.zeros(10, dtype=np.float32), np.zeros(11, dtype=np.float32), 0.5)
    with pytest.raises(BlendError, match=r"\[0, 1\]"):
        blend(np.zeros(10, dtype=np.float32), np.zeros(10, dtype=np.float32), 1.5)


def test_blend_rejects_non_mono_inputs() -> None:
    with pytest.raises(BlendError, match="mono"):
        blend(np.zeros((2, 8), dtype=np.float32), np.zeros((2, 8), dtype=np.float32), 0.5)


class FakeSeparatorForBlend:
    """Minimal helper so the blend tests do not depend on the pipeline's fakes."""

    def __init__(self, *, different: bool) -> None:
        self.different = different

    def apply(self, samples: np.ndarray) -> np.ndarray:
        return (samples * 0.5).astype(np.float32) if self.different else samples.copy()


# --- separation stage per preset ------------------------------------------------------------


@pytest.mark.parametrize("level", PRESET_ORDER)
def test_identity_separator_is_inaudible_at_every_level(level: str, fake_identity) -> None:
    audio = signal()
    output = separate_and_blend(fake_identity, audio, SR, preset=level)
    assert output.dtype == np.float32
    assert output.size == audio.size
    assert np.array_equal(output, audio), "a no-op separator must not add rounding noise"


@pytest.mark.parametrize("level", PRESET_ORDER)
def test_a_destructive_separator_attenuates_by_one_minus_blend(level: str, fake_silence) -> None:
    audio = signal()
    preset = get_preset(level)
    output = separate_and_blend(fake_silence, audio, SR, preset=level)
    expected = db(1.0 - preset.blend)
    if preset.blend == 1.0:
        assert not np.any(output)
    else:
        assert gain_db(audio, output) == pytest.approx(expected, abs=0.02)
        assert np.allclose(output, audio * (1.0 - preset.blend), atol=1e-6)


@pytest.mark.parametrize("level", PRESET_ORDER)
def test_six_db_separator_moves_the_level_by_the_blended_amplitude(
    level: str, fake_attenuate
) -> None:
    """The mix is linear in amplitude, so the gain is `1 + blend*(g-1)` in dB, not `blend*6`."""
    audio = signal()
    preset = get_preset(level)
    output = separate_and_blend(fake_attenuate, audio, SR, preset=level)
    expected = db(1.0 + preset.blend * (10.0 ** (-6.0 / 20.0) - 1.0))
    assert gain_db(audio, output) == pytest.approx(expected, abs=0.02)


def test_gentle_leaves_more_of_the_original_than_strict(fake_silence) -> None:
    audio = signal()
    gentle = separate_and_blend(fake_silence, audio, SR, preset="gentle")
    strict = separate_and_blend(fake_silence, audio, SR, preset="strict")
    assert rms_db(gentle) > rms_db(strict)


def test_strict_returns_the_isolated_stem_untouched(fake_attenuate) -> None:
    audio = signal()
    output = separate_and_blend(fake_attenuate, audio, SR, preset="strict")
    stem = (audio * fake_attenuate.linear_gain).astype(np.float32)
    assert np.array_equal(output, stem), "blend 1.0 must be the stem, sample for sample"
    # Three 480 ms chunks cover one second; the stage blends, it does not re-run the model.
    assert fake_attenuate.calls == 3


def test_output_length_is_exact_for_an_odd_input(fake_identity) -> None:
    audio = signal(1.2)[: 48_000 + 7]
    output = separate_and_blend(fake_identity, audio, SR)
    assert output.size == audio.size == 48_007


def test_the_separator_sees_the_model_chunk_not_the_whole_file(fake_identity) -> None:
    audio = signal(3.0)
    separate_and_blend(fake_identity, audio, SR, preset="balanced")
    expected = int(round(SR * DEFAULT_CHUNK_MS / 1000.0))
    assert max(fake_identity.chunk_sizes) == expected
    assert sum(fake_identity.chunk_sizes) == audio.size


def test_a_stage_is_reset_once_per_stream(fake_identity) -> None:
    stage = SeparationStage(fake_identity, "balanced")
    audio = signal(2.0)
    stage.process(audio, SR)
    assert fake_identity.resets == 1
    stage.process(audio, SR)
    assert fake_identity.resets == 2, "a second file must not inherit the first one's state"


def test_stage_accepts_a_preset_object_or_a_name(fake_identity) -> None:
    audio = signal(0.5)
    by_name = SeparationStage(fake_identity, "strict")
    by_object = SeparationStage(fake_identity, get_preset("strict"))
    assert by_name.preset is by_object.preset is PRESETS["strict"]
    assert np.array_equal(by_name.process(audio, SR), by_object.process(audio, SR))


def test_strict_chunk_size_comes_from_the_model_not_the_file_chunker(fake_identity) -> None:
    """The 10 s file chunk must never reach the model: it is fed 480 ms (D-027)."""
    audio = signal(12.0)
    stage = SeparationStage(fake_identity, "balanced")
    stage.process(audio, SR)
    file_chunk = ChunkGrid(total=audio.size).frame
    assert file_chunk == 480_000
    assert max(fake_identity.chunk_sizes) < file_chunk
