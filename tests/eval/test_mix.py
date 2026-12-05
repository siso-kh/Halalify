"""T1 step 1.5: the mixer, the phone chain and the three controls.

Every check here is a property the harness later depends on: a requested SNR that was not really
delivered would make every attenuation number in the report a guess, and a phone clip that still
carries 5 kHz content would not exercise the band-limited case at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from eval.mix import (
    MAX_CLIP_SECONDS,
    MIX_SR,
    PEAK_CEILING,
    PHONE_BAND,
    PHONE_CUT_HZ,
    SNR_LEVELS,
    band_limit,
    conversation,
    fit_length,
    mix_at_snr,
    music_only,
    phone_chain,
    plan_jobs,
    render_job,
    rms,
    rms_db,
    silence,
    speakers_for,
    soft_clip,
    speech_only,
)
from eval.schema import CATEGORIES, CATEGORY_LIST, ID_PATTERN
from eval.speech_bank import BANK_SR


def speech_like(seconds: float = 4.0, *, sample_rate: int = MIX_SR) -> np.ndarray:
    """Harmonic, syllable-modulated tone: enough structure that level bugs are visible."""
    t = np.arange(int(round(seconds * sample_rate)), dtype=np.float64) / sample_rate
    f0 = 140.0 + 12.0 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sample_rate
    timbre = sum(np.sin(order * phase) / order for order in range(1, 7))
    envelope = np.clip(np.sin(2 * np.pi * 3.0 * t), 0.0, None) ** 0.5
    return (0.5 * timbre * envelope).astype(np.float32)


def bed_like(seconds: float = 4.0, *, sample_rate: int = MIX_SR, seed: int = 11) -> np.ndarray:
    """Noise with a low-frequency tilt, so it behaves like a music bed rather than white noise."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(int(round(seconds * sample_rate)))
    spectrum = np.fft.rfft(noise)
    frequencies = np.fft.rfftfreq(len(noise), 1.0 / sample_rate)
    spectrum /= 1.0 + (frequencies / 600.0) ** 2
    return (0.3 * np.fft.irfft(spectrum, n=len(noise))).astype(np.float32)


def energy_fraction_above(samples: np.ndarray, hz: float, sample_rate: int = MIX_SR) -> float:
    power = np.abs(np.fft.rfft(samples)) ** 2
    frequencies = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)
    total = float(power.sum())
    return float(power[frequencies > hz].sum()) / total if total else 0.0


def energy_fraction_between(
    samples: np.ndarray, low: float, high: float, sample_rate: int = MIX_SR
) -> float:
    power = np.abs(np.fft.rfft(samples)) ** 2
    frequencies = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)
    total = float(power.sum())
    return float(power[(frequencies >= low) & (frequencies <= high)].sum()) / total if total else 0.0


# -- level math --------------------------------------------------------------


@pytest.mark.parametrize("snr", SNR_LEVELS)
def test_realised_snr_matches_request(snr: float) -> None:
    result = mix_at_snr(speech_like(), bed_like(), snr)
    assert abs(result.snr_error_db) <= 0.5, f"requested {snr} dB, realised {result.realised_snr_db:.2f}"
    # The reported stems must be the ones that actually went into the sum.
    assert result.realised_snr_db == pytest.approx(result.speech_rms_db - result.music_rms_db, abs=0.01)


@pytest.mark.parametrize("snr", SNR_LEVELS)
def test_snr_is_delivered_far_more_exactly_than_the_tolerance(snr: float) -> None:
    """0.01 dB here, so a 1 dB mistake in the scaling would fail the 0.5 dB gate outright."""
    assert abs(mix_at_snr(speech_like(), bed_like(), snr).snr_error_db) < 0.01


def test_speech_level_is_what_the_bed_is_moved_to() -> None:
    """The speech stem is the reference: it only ever moves by the shared headroom gain."""
    speech = speech_like()
    result = mix_at_snr(speech, bed_like(), 0.0)
    assert result.speech_rms_db == pytest.approx(rms_db(speech) + result.headroom_db, abs=0.01)
    assert result.music_rms_db == pytest.approx(result.speech_rms_db - result.requested_snr_db, abs=0.01)


def test_mix_preserves_duration_exactly() -> None:
    speech = speech_like(3.3)
    result = mix_at_snr(speech, bed_like(4.0), 0.0)
    assert len(result.samples) == len(speech)


def test_mix_never_exceeds_full_scale() -> None:
    loud_speech = speech_like() * 3.0
    loud_bed = bed_like() * 3.0
    for snr in SNR_LEVELS:
        result = mix_at_snr(loud_speech, loud_bed, snr)
        assert result.peak_dbfs <= 0.0
        assert np.max(np.abs(result.samples)) <= PEAK_CEILING + 1e-6


def test_loud_mix_is_turned_down_instead_of_clipped() -> None:
    result = mix_at_snr(speech_like() * 2.0, bed_like() * 2.0, 10.0)
    assert result.headroom_db < 0.0
    assert abs(result.snr_error_db) < 0.01  # both stems scaled: the ratio must survive


def test_silent_stems_are_rejected_rather_than_divided_by_zero() -> None:
    with pytest.raises(ValueError, match="digital silence"):
        mix_at_snr(silence(MIX_SR), bed_like(), 0.0)
    with pytest.raises(ValueError, match="digital silence"):
        mix_at_snr(speech_like(), silence(MIX_SR), 0.0)
    with pytest.raises(ValueError, match="empty"):
        mix_at_snr(np.zeros(0, dtype=np.float32), bed_like(), 0.0)


def test_short_bed_is_tiled_to_the_speech_length() -> None:
    bed = bed_like(1.0)
    fitted = fit_length(bed, int(2.5 * MIX_SR))
    assert len(fitted) == int(2.5 * MIX_SR)
    assert fitted[0] == pytest.approx(bed[0])
    assert fitted[len(bed)] == pytest.approx(bed[0])


# -- controls ----------------------------------------------------------------


def test_speech_only_is_sample_identical() -> None:
    speech = speech_like()
    out = speech_only(speech)
    assert out.dtype == np.float32
    assert np.array_equal(out, speech)


def test_speech_only_returns_an_independent_copy() -> None:
    speech = speech_like()
    out = speech_only(speech)
    out[:] = 0.0
    assert np.max(np.abs(speech)) > 0.1


def test_music_only_is_exactly_the_requested_length() -> None:
    bed = bed_like(1.0)
    out = music_only(bed, MIX_SR * 3)
    assert len(out) == MIX_SR * 3
    assert np.array_equal(out[: len(bed)], bed)


def test_silence_is_digital_zero() -> None:
    out = silence(1000)
    assert len(out) == 1000
    assert not np.any(out)


# -- phone chain -------------------------------------------------------------


def test_phone_chain_removes_everything_above_3_6_khz() -> None:
    rng = np.random.default_rng(5)
    white = (0.3 * rng.standard_normal(MIX_SR * 2)).astype(np.float32)
    assert energy_fraction_above(white, 3_600.0) > 0.5  # the input does carry treble
    out = phone_chain(white, seed=3)
    assert energy_fraction_above(out, 3_600.0) < 0.01
    assert energy_fraction_above(out, 250.0) > 0.0  # and it is not a silent clip


def test_phone_chain_preserves_duration_to_the_sample() -> None:
    odd = speech_like(2.0)[:-7]  # 96 000 - 7 samples: resampling must not move the length
    assert len(phone_chain(odd, seed=1)) == len(odd)


def test_phone_chain_leaves_a_noise_floor_on_silence() -> None:
    out = phone_chain(silence(MIX_SR), seed=2)
    level = rms_db(out)
    assert -70.0 < level < -30.0, level
    assert energy_fraction_above(out, 3_600.0) < 0.01


def test_phone_band_is_what_the_filter_delivers() -> None:
    rng = np.random.default_rng(9)
    white = rng.standard_normal(MIX_SR).astype(np.float32)
    out = band_limit(white, MIX_SR)
    low, high = PHONE_BAND
    assert energy_fraction_above(out, 3_600.0) < 1e-9
    # 3.4 kHz is the -3 dB corner, so the 3.4-3.6 kHz transition band still carries a few %.
    assert energy_fraction_above(out, high) < 0.05
    # And essentially all of what survives sits inside the telephone band.
    assert rms(out) > 0.0
    assert energy_fraction_between(out, low, PHONE_CUT_HZ) > 0.95


def test_soft_clip_respects_its_ceiling() -> None:
    out = soft_clip(np.array([0.0, 1.0, -1.0, 5.0, -5.0], dtype=np.float32))
    assert np.max(np.abs(out)) <= 0.95 + 1e-6
    assert np.all(np.isfinite(out))


def test_speaker_counts_follow_the_category() -> None:
    # A bare bed has no voices, and a conversation always has two: the schema rejects else.
    assert speakers_for("music-only", "music") == 0
    assert speakers_for("silence", "silence") == 0
    assert speakers_for("lecture-music", "mix") == 1
    assert speakers_for("phone-noisy", "phone") == 1
    assert speakers_for("conversation", "conversation") == 2


def test_conversation_overlaps_two_turns() -> None:
    first = speech_like(3.0)
    second = speech_like(3.0) * 0.8
    out = conversation(first, second, overlap=0.5)
    assert len(first) < len(out) <= int(MAX_CLIP_SECONDS * MIX_SR)
    assert np.max(np.abs(out)) <= 0.9 + 1e-6


# -- plan --------------------------------------------------------------------


def fake_banks() -> dict[str, list[dict]]:
    banks: dict[str, list[dict]] = {}
    for language, count in (("en", 60), ("ar", 45)):
        banks[language] = [
            {
                "id": f"seg-{language}-{number:03d}",
                "language": language,
                "speaker": f"{language}-speaker-{number % 7}",
                "path": f"eval/data/speech_bank/{language}/seg-{language}-{number:03d}.wav",
                "duration_s": 20.0,
                "sample_rate": BANK_SR,
                "channels": 1,
                "transcript": f"segment {number}",
                "source_ids": [f"corpus:{language}:{number}"],
            }
            for number in range(1, count + 1)
        ]
    return banks


def fake_beds() -> list[dict]:
    families = ("percussion-bass", "pad-chords", "pluck-oud", "bowed-strings")
    return [
        {
            "id": f"bed-{family}-{number:02d}",
            "family": family,
            "path": f"eval/data/music/bed-{family}-{number:02d}.wav",
            "duration_s": 40.0,
            "sample_rate": MIX_SR,
            "channels": 1,
        }
        for family in families
        for number in range(1, 7)
    ]


def test_plan_fills_the_coverage_matrix() -> None:
    jobs = plan_jobs(fake_banks(), fake_beds())
    assert len(jobs) == 50
    counts: dict[str, int] = {}
    for job in jobs:
        counts[job.category] = counts.get(job.category, 0) + 1
    for category in CATEGORY_LIST:
        if category.target is not None:
            assert counts.get(category.name, 0) == category.target, category.name


def test_plan_ids_are_unique_and_match_the_schema() -> None:
    ids = [job.id for job in plan_jobs(fake_banks(), fake_beds())]
    assert len(set(ids)) == len(ids)
    assert all(ID_PATTERN.match(clip_id) for clip_id in ids)
    assert "mus-nn-01" in ids and "lec-en-01" in ids and "sil-nn-01" in ids


def test_plan_respects_each_category_s_contract() -> None:
    jobs = plan_jobs(fake_banks(), fake_beds())
    for job in jobs:
        spec = CATEGORIES[job.category]
        if spec.has_music is True:
            assert job.bed is not None, job.id
            assert job.bed["family"] in ("percussion-bass", "pad-chords", "pluck-oud", "bowed-strings")
        else:
            assert job.bed is None, job.id
        if job.kind in ("mix", "conversation"):
            assert job.snr_db in SNR_LEVELS, job.id
        if job.category == "conversation":
            assert len(job.segments) == 2
            assert job.segments[0]["speaker"] != job.segments[1]["speaker"]


def test_plan_is_deterministic() -> None:
    first = [job.id for job in plan_jobs(fake_banks(), fake_beds())]
    second = [job.id for job in plan_jobs(fake_banks(), fake_beds())]
    assert first == second


def test_plan_needs_a_bed_for_every_music_category() -> None:
    with pytest.raises(Exception, match="no music beds"):
        plan_jobs(fake_banks(), [])


# -- rendering ---------------------------------------------------------------


def test_render_speech_only_is_untouched_at_the_bank_rate() -> None:
    segment = speech_like(2.0, sample_rate=BANK_SR)
    entry = {"id": "seg-en-001", "path": "unused.wav", "transcript": "hello", "source_ids": ["x"]}

    def loader(_entry, *, sample_rate):
        assert sample_rate == BANK_SR  # no resampling on the guard clip at all
        return segment

    samples, recipe, rate = render_job(
        type("J", (), {"kind": "speech", "segments": (entry,), "seed": 1, "id": "spch-en-01", "category": "speech-only", "language": "en", "number": 1, "snr_db": None, "bed": None})(),
        load_segment=loader,
    )
    assert rate == BANK_SR
    assert np.array_equal(samples, segment)
    assert recipe["kind"] == "speech-only"


def test_render_mix_records_the_realised_snr() -> None:
    segment = speech_like(2.0)
    bed = bed_like(3.0)
    job = type(
        "J",
        (),
        {
            "kind": "mix",
            "segments": ({"id": "seg-en-001", "transcript": "hello", "source_ids": ["x"]},),
            "snr_db": -5.0,
            "bed": {"id": "bed-pad-chords-01", "family": "pad-chords", "path": "unused.wav"},
            "seed": 1,
        },
    )()
    samples, recipe, rate = render_job(
        job,
        load_segment=lambda entry, *, sample_rate: segment,
        load_bed=lambda entry: bed,
    )
    assert rate == MIX_SR
    assert recipe["kind"] == "mix"
    assert recipe["requested_snr_db"] == -5.0
    assert abs(recipe["snr_db"] - (-5.0)) < 0.5
    assert len(samples) == len(segment)
    assert rms(samples) > 0.0
