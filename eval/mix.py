"""Mixer: speech over music at a *measured* SNR, the phone chain, and the controls (T1 1.5).

Two things are fixed by the work statement here. First, voice quality beats removal quality, so
the speech stem is never touched: its level stays exactly as the bank normalised it and the music
is brought to it, not the other way round. Second, "−5 dB SNR" has to be a measurement, so
`mix_at_snr` builds the two stems, measures both, and reports the realised ratio next to the
requested one instead of assuming the arithmetic worked.

The phone chain is the worst case the app must survive: a 300-3400 Hz band (everything above
3.6 kHz is removed outright — the harness measures exactly that), an 8 kHz round trip, a soft
clip, and a pink-noise floor. The three controls are there to make regressions visible: a
speech-only clip must come out bit-identical, a music-only clip is the attenuation ground truth,
and silence is a legitimate input the pipeline has to pass through gracefully (D-014).
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .fetch import FetchError, resolve_data_dir
from .music import FAMILIES, load_index as load_music_index
from .schema import CATEGORIES
from .speech_bank import BANK_SR, decode_mono, load_index as load_bank_index, resample_mono

#: Everything in the set is produced at 48 kHz mono, the rate the pipeline runs at; only the
#: speech-only control keeps the bank's native 16 kHz so it stays bit-identical to its source.
MIX_SR = 48_000
#: The three levels the matrix asks for: music well under, at, and above the speech.
SNR_LEVELS = (10.0, 0.0, -5.0)
#: Anything at or below this peak survives a 16-bit write without a single clipped sample.
PEAK_CEILING = 0.99
PHONE_SR = 8_000
PHONE_BAND = (300.0, 3400.0)
PHONE_CUT_HZ = 3_600.0
PHONE_NOISE_DBFS = -45.0
SILENCE_SECONDS = 12.0
MAX_CLIP_SECONDS = 60.0
INDEX_NAME = "index.json"

#: How the 50 clips are composed. `families` is the bed rotation for that category, `snr` cycles
#: through the requested levels, and the segment counts are the matrix targets from schema.py.
CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    # The main use case: real speech with a full band at all three levels.
    "lecture-music": {"en": 4, "ar": 4, "snr": (10.0, 0.0, -5.0), "families": None, "bed": True},
    # Music under talk: quieter bed, soft families, so a news read is not drowned.
    "news-bed": {
        "en": 4,
        "ar": 4,
        "snr": (10.0, 10.0, 0.0, 10.0),
        "families": ("pad-chords", "bowed-strings"),
        "bed": True,
    },
    # Pitched interference right where the formants are.
    "spoken-instruments": {
        "en": 3,
        "ar": 3,
        "snr": (0.0, -5.0),
        "families": ("pluck-oud", "bowed-strings"),
        "bed": True,
    },
    # Two voices overlapping, with a bed underneath.
    "conversation": {
        "en": 3,
        "ar": 3,
        "snr": (0.0,),
        "families": ("pad-chords", "percussion-bass"),
        "bed": True,
    },
    # No bed at all: the telephone band, clipping and noise are the degradation.
    "phone-noisy": {"en": 3, "ar": 3, "snr": None, "families": None, "bed": False},
    # The regression guard: must come through unchanged.
    "speech-only": {"en": 3, "ar": 3, "snr": None, "families": None, "bed": False},
}
MUSIC_ONLY_COUNT = 8
SILENCE_COUNT = 2


# -- level math --------------------------------------------------------------


def rms(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def rms_db(samples: np.ndarray) -> float:
    """Level of a signal in dBFS, floored so digital silence is -120 dB rather than -inf."""
    return 20.0 * np.log10(max(rms(samples), 1e-6))


def db_to_amplitude(decibels: float) -> float:
    return float(10.0 ** (decibels / 20.0))


def peak_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -120.0
    return 20.0 * np.log10(max(float(np.max(np.abs(samples))), 1e-6))


def fit_length(samples: np.ndarray, count: int, *, offset: int = 0) -> np.ndarray:
    """Exactly `count` samples from `samples`, tiling it when the bed is too short."""
    if count <= 0:
        raise ValueError("length must be positive")
    if samples.size == 0:
        raise ValueError("cannot fit a signal that holds no samples")
    if offset + count <= samples.size:
        return samples[offset : offset + count].copy()
    needed = offset + count
    repeats = -(-needed // samples.size)
    return np.tile(samples, repeats)[offset : offset + count].copy()


def enforce_peak(samples: np.ndarray, ceiling: float = PEAK_CEILING) -> tuple[np.ndarray, float]:
    """Scale down only, so the clip cannot clip; returns the signal and the gain applied in dB."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= ceiling or peak == 0.0:
        return samples.astype(np.float32), 0.0
    gain = ceiling / peak
    return (samples * gain).astype(np.float32), 20.0 * np.log10(gain)


@dataclass(frozen=True)
class MixResult:
    """One mixed clip plus the numbers that justify calling its SNR what it is."""

    samples: np.ndarray
    requested_snr_db: float
    realised_snr_db: float
    speech_rms_db: float
    music_rms_db: float
    headroom_db: float
    peak_dbfs: float

    @property
    def snr_error_db(self) -> float:
        return self.realised_snr_db - self.requested_snr_db


def mix_at_snr(
    speech: np.ndarray,
    music: np.ndarray,
    snr_db: float,
    *,
    ceiling: float = PEAK_CEILING,
) -> MixResult:
    """Sum `speech` and `music` so their RMS ratio is `snr_db`, without touching the speech level.

    The speech stem is the reference: the bed is scaled to sit `snr_db` below it. If the sum
    would clip, *both* stems are attenuated by the same gain, which leaves the ratio unchanged
    and is why the realised SNR is measured on the two stems rather than assumed.
    """
    speech = np.asarray(speech, dtype=np.float32)
    music = np.asarray(music, dtype=np.float32)
    if speech.size == 0:
        raise ValueError("speech is empty; nothing to mix")
    if rms(speech) == 0.0:
        raise ValueError("speech is digital silence; its SNR would be undefined")
    if rms(music) == 0.0:
        raise ValueError("music bed is digital silence; its SNR would be undefined")

    bed = fit_length(music, len(speech))
    target_music_rms = rms(speech) / db_to_amplitude(snr_db)
    bed_scaled = bed * np.float32(target_music_rms / rms(bed))

    headroom_db = 0.0
    peak = float(np.max(np.abs(speech + bed_scaled)))
    if peak > ceiling:
        headroom_db = 20.0 * np.log10(ceiling / peak)
        gain = np.float32(db_to_amplitude(headroom_db))
        speech = speech * gain
        bed_scaled = bed_scaled * gain

    mixed = (speech + bed_scaled).astype(np.float32)
    # Measured on the two stems that were actually summed, not on the requested numbers.
    realised = 20.0 * np.log10(max(rms(speech), 1e-9) / max(rms(bed_scaled), 1e-9))
    return MixResult(
        samples=mixed,
        requested_snr_db=float(snr_db),
        realised_snr_db=float(realised),
        speech_rms_db=rms_db(speech),
        music_rms_db=rms_db(bed_scaled),
        headroom_db=float(headroom_db),
        peak_dbfs=peak_db(mixed),
    )


# -- controls ----------------------------------------------------------------


def speech_only(samples: np.ndarray) -> np.ndarray:
    """The regression guard: a clean clip the pipeline must return essentially unchanged."""
    return np.array(samples, dtype=np.float32, copy=True)


def music_only(samples: np.ndarray, count: int) -> np.ndarray:
    """Attenuation ground truth: a bed with nothing else in it."""
    return fit_length(np.asarray(samples, dtype=np.float32), count)


def silence(count: int) -> np.ndarray:
    """Digital silence of exactly `count` samples — an input the app must not choke on."""
    if count <= 0:
        raise ValueError("length must be positive")
    return np.zeros(count, dtype=np.float32)


# -- phone chain -------------------------------------------------------------


def _butterworth_gain(
    frequencies: np.ndarray, cutoff: float, order: int, *, highpass: bool = False
) -> np.ndarray:
    safe = np.maximum(frequencies, 1e-9)
    ratio = (cutoff / safe) if highpass else (safe / cutoff)
    return 1.0 / np.sqrt(1.0 + ratio ** (2 * order))


def band_limit(
    samples: np.ndarray,
    sample_rate: int,
    low: float = PHONE_BAND[0],
    high: float = PHONE_BAND[1],
    *,
    order: int = 4,
    cut: float = PHONE_CUT_HZ,
) -> np.ndarray:
    """Butterworth-shaped 300-3400 Hz band with nothing at all above `cut`.

    The hard stop is deliberate: a telephone band is 300-3400 Hz, and the acceptance check is
    "under 1 % of the energy above 3.6 kHz". Leaving a filter skirt there would make the check
    depend on the input's spectrum instead of the chain's behaviour.
    """
    spectrum = np.fft.rfft(np.asarray(samples, dtype=np.float64))
    frequencies = np.fft.rfftfreq(len(samples), 1.0 / sample_rate)
    gain = _butterworth_gain(frequencies, low, order, highpass=True)
    gain *= _butterworth_gain(frequencies, high, order)
    gain[frequencies > cut] = 0.0
    return np.fft.irfft(spectrum * gain, n=len(samples)).astype(np.float32)


def soft_clip(samples: np.ndarray, *, drive_db: float = 3.0, ceiling: float = 0.95) -> np.ndarray:
    """Push the signal 3 dB into a tanh, then normalise: loud and distorted, but never clipped.

    The normalisation makes a full-scale sample land exactly on 1.0; anything that arrives above
    full scale is held there, which is what a handset's limiter does.
    """
    gain = db_to_amplitude(drive_db)
    shaped = np.tanh(gain * np.asarray(samples, dtype=np.float64)) / np.tanh(gain)
    return (ceiling * np.clip(shaped, -1.0, 1.0)).astype(np.float32)


def pink_noise(count: int, *, rng: np.random.Generator, sample_rate: int = MIX_SR) -> np.ndarray:
    """Unit-RMS pink noise: white noise shaped by 1/sqrt(f), which is what a room sounds like."""
    if count <= 0:
        raise ValueError("length must be positive")
    white = rng.standard_normal(count)
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(count, 1.0 / sample_rate)
    shape = np.zeros_like(frequencies)
    shape[1:] = 1.0 / np.sqrt(frequencies[1:])
    shaped = np.fft.irfft(spectrum * shape, n=count)
    level = rms(shaped)
    return (shaped / level if level > 0 else shaped).astype(np.float32)


def _fit_exact(samples: np.ndarray, count: int) -> np.ndarray:
    """ffmpeg's resampler can return a few samples more or fewer; the clip length is fixed."""
    if len(samples) >= count:
        return samples[:count].astype(np.float32)
    return np.pad(samples, (0, count - len(samples))).astype(np.float32)


def phone_chain(
    samples: np.ndarray,
    *,
    sample_rate: int = MIX_SR,
    seed: int = 0,
    noise_dbfs: float = PHONE_NOISE_DBFS,
) -> np.ndarray:
    """Bandlimit, 8 kHz round trip, soft clip, noise floor, bandlimit again.

    The second bandlimit is not redundant: the noise floor is added after the codec round trip
    and would otherwise sit above 3.4 kHz, which a real handset never delivers.
    """
    count = len(samples)
    worked = band_limit(samples, sample_rate)
    if sample_rate != PHONE_SR:
        worked = resample_mono(worked, sample_rate, PHONE_SR)
        worked = resample_mono(worked, PHONE_SR, sample_rate)
    worked = _fit_exact(worked, count)
    worked = soft_clip(worked)
    rng = np.random.default_rng([seed, 7919])
    floor = pink_noise(count, rng=rng, sample_rate=sample_rate) * db_to_amplitude(noise_dbfs)
    worked = band_limit(worked + floor, sample_rate)
    worked = _fit_exact(worked, count)
    return enforce_peak(worked)[0]


def conversation(primary: np.ndarray, secondary: np.ndarray, *, overlap: float = 0.45) -> np.ndarray:
    """Two speakers whose turns overlap: `secondary` starts before `primary` has finished."""
    primary = np.asarray(primary, dtype=np.float32)
    secondary = np.asarray(secondary, dtype=np.float32)
    start = int(len(primary) * overlap)
    count = min(max(len(primary), start + len(secondary)), int(MAX_CLIP_SECONDS * MIX_SR))
    mixed = np.zeros(count, dtype=np.float32)
    mixed[: len(primary)] += primary[:count]
    tail = secondary[: max(0, count - start)]
    mixed[start : start + len(tail)] += tail
    return enforce_peak(mixed, ceiling=0.9)[0]


# -- composition plan --------------------------------------------------------


@dataclass(frozen=True)
class Job:
    """One clip to build: what it is, which source material, and at what level."""

    category: str
    language: str
    number: int
    kind: str  # mix | conversation | phone | speech | music | silence
    segments: tuple[dict[str, Any], ...] = ()
    snr_db: float | None = None
    bed: dict[str, Any] | None = None
    seed: int = 0

    @property
    def id(self) -> str:
        prefix = CATEGORIES[self.category].prefix
        token = "nn" if self.language == "none" else self.language
        return f"{prefix}-{token}-{self.number:02d}"


def plan_jobs(banks: dict[str, list[dict[str, Any]]], beds: list[dict[str, Any]]) -> list[Job]:
    """The whole 50-clip plan, in a fixed order, from the bank and bed indexes.

    Pure: it reads the two indexes and nothing else, so the composition can be checked against
    the coverage matrix without decoding a single sample.
    """
    if not beds:
        raise FetchError("no music beds; run `python -m eval.music --make` first")
    by_family: dict[str, list[dict[str, Any]]] = {}
    for bed in beds:
        by_family.setdefault(str(bed["family"]), []).append(bed)

    cursors = {language: 0 for language in ("en", "ar")}
    jobs: list[Job] = []

    def next_segment(language: str) -> dict[str, Any]:
        bank = banks.get(language) or []
        position = cursors[language]
        if position >= len(bank):
            raise FetchError(
                f"speech bank '{language}' has {len(bank)} segments; the plan needs more"
            )
        cursors[language] = position + 1
        return bank[position]

    def next_pair(language: str) -> tuple[dict[str, Any], dict[str, Any]]:
        first = next_segment(language)
        bank = banks[language]
        for step in range(len(bank)):
            candidate = next_segment(language)
            if candidate["speaker"] != first["speaker"]:
                return first, candidate
            if step == len(bank) - 1:
                raise FetchError(f"speech bank '{language}' has only one speaker; a conversation needs two")
        raise FetchError(f"speech bank '{language}' has only one speaker; a conversation needs two")

    def bed_for(families: tuple[str, ...] | None, position: int) -> dict[str, Any]:
        pool = families or FAMILIES
        family = pool[position % len(pool)]
        candidates = by_family.get(family) or beds
        return candidates[(position // len(pool)) % len(candidates)]

    for category, spec in CATEGORY_SPECS.items():
        for language in ("en", "ar"):
            for index in range(int(spec[language])):
                number = index + 1
                levels = spec["snr"]
                level = levels[index % len(levels)] if levels else None
                # Only the categories that carry music get a bed; the others must not claim one.
                bed = bed_for(spec["families"], index) if spec["bed"] else None
                if category == "phone-noisy":
                    jobs.append(Job(category, language, number, "phone", (next_segment(language),), None, None, number))
                elif category == "speech-only":
                    jobs.append(Job(category, language, number, "speech", (next_segment(language),), None, None, number))
                elif category == "conversation":
                    pair = next_pair(language)
                    jobs.append(Job(category, language, number, "conversation", pair, level, bed, number))
                else:
                    jobs.append(Job(category, language, number, "mix", (next_segment(language),), level, bed, number))

    for index in range(MUSIC_ONLY_COUNT):
        jobs.append(Job("music-only", "none", index + 1, "music", (), None, beds[index % len(beds)], index + 1))
    for index in range(SILENCE_COUNT):
        jobs.append(Job("silence", "none", index + 1, "silence", (), None, None, index + 1))
    return jobs


# -- rendering ---------------------------------------------------------------


def write_clip(path: Path, samples: np.ndarray, sample_rate: int = MIX_SR) -> None:
    """Write mono 16-bit PCM with an exact inverse of the read scaling.

    ffmpeg decodes 16-bit PCM as `sample / 32768`, so writing back must multiply by 32768 (not
    32767) for a 16-bit source to survive a round trip sample for sample. That exactness is what
    lets the speech-only control be asserted bit-identical to the bank segment it came from.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(np.asarray(samples, dtype=np.float64) * 32768.0), -32768, 32767)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.astype("<i2").tobytes())


def _load_segment(entry: dict[str, Any], *, sample_rate: int) -> np.ndarray:
    return decode_mono(Path(entry["path"]), sample_rate)


def _load_bed(entry: dict[str, Any]) -> np.ndarray:
    return decode_mono(Path(entry["path"]), MIX_SR)


def render_job(job: Job, *, load_segment=_load_segment, load_bed=_load_bed) -> tuple[np.ndarray, dict[str, Any], int]:
    """Build one clip. Returns (samples, recipe, sample_rate)."""
    if job.kind == "silence":
        count = int(round(SILENCE_SECONDS * MIX_SR))
        return silence(count), {"generator": "eval.mix", "kind": "silence", "seed": job.seed}, MIX_SR

    if job.kind == "music":
        assert job.bed is not None
        bed = load_bed(job.bed)
        count = int(round(float(job.bed["duration_s"]) * MIX_SR))
        return music_only(bed, count), {
            "generator": "eval.mix",
            "kind": "music-only",
            "bed": job.bed["id"],
            "seed": job.seed,
        }, MIX_SR

    if job.kind == "speech":
        # Native rate, no processing at all: the guard clip is bit-identical to its source.
        segment = load_segment(job.segments[0], sample_rate=BANK_SR)
        return speech_only(segment), {
            "generator": "eval.mix",
            "kind": "speech-only",
            "source": job.segments[0]["id"],
            "seed": job.seed,
        }, BANK_SR

    if job.kind == "phone":
        segment = load_segment(job.segments[0], sample_rate=MIX_SR)
        worked = phone_chain(segment, seed=job.seed)
        return worked, {
            "generator": "eval.mix",
            "kind": "phone",
            "source": job.segments[0]["id"],
            "degradations": [
                f"band:{PHONE_BAND[0]:g}-{PHONE_BAND[1]:g}",
                f"resample:{PHONE_SR}",
                "soft-clip:+3db",
                f"noise:{PHONE_NOISE_DBFS:g}dbfs",
            ],
            "seed": job.seed,
        }, MIX_SR

    if job.kind == "conversation":
        assert job.bed is not None and job.snr_db is not None
        first = load_segment(job.segments[0], sample_rate=MIX_SR)
        second = load_segment(job.segments[1], sample_rate=MIX_SR)
        speech = conversation(first, second)
        result = mix_at_snr(speech, load_bed(job.bed), job.snr_db)
        return result.samples, {
            "generator": "eval.mix",
            "kind": "conversation",
            "sources": [job.segments[0]["id"], job.segments[1]["id"]],
            "bed": job.bed["id"],
            "snr_db": round(result.realised_snr_db, 3),
            "requested_snr_db": job.snr_db,
            "headroom_db": round(result.headroom_db, 3),
            "overlap": True,
            "seed": job.seed,
        }, MIX_SR

    assert job.bed is not None and job.snr_db is not None
    segment = load_segment(job.segments[0], sample_rate=MIX_SR)
    result = mix_at_snr(segment, load_bed(job.bed), job.snr_db)
    return result.samples, {
        "generator": "eval.mix",
        "kind": "mix",
        "source": job.segments[0]["id"],
        "bed": job.bed["id"],
        "snr_db": round(result.realised_snr_db, 3),
        "requested_snr_db": job.snr_db,
        "headroom_db": round(result.headroom_db, 3),
        "speech_rms_dbfs": round(result.speech_rms_db, 2),
        "music_rms_dbfs": round(result.music_rms_db, 2),
        "seed": job.seed,
    }, MIX_SR


# -- writer ------------------------------------------------------------------


def speakers_for(category: str, kind: str) -> int:
    """How many voices the clip contains: none for a bare bed, two for a conversation."""
    if category in ("music-only", "silence"):
        return 0
    if kind == "conversation":
        return 2
    return 1


def _entry_for(
    job: Job,
    samples: np.ndarray,
    recipe: dict[str, Any],
    sample_rate: int,
    relative: Path,
) -> dict[str, Any]:
    speakers = speakers_for(job.category, job.kind)
    if job.kind == "silence":
        transcript = None
    elif job.kind == "conversation":
        transcript = " ".join(segment.get("transcript") or "" for segment in job.segments).strip() or None
    else:
        transcript = job.segments[0].get("transcript") if job.segments else None

    source_ids: list[str] = []
    for segment in job.segments:
        source_ids.extend(segment.get("source_ids") or [])

    entry: dict[str, Any] = {
        "id": job.id,
        "category": job.category,
        "language": job.language,
        "path": str(Path("eval") / "data" / relative),
        "duration_s": round(len(samples) / sample_rate, 3),
        "sample_rate": sample_rate,
        "channels": 1,
        "speakers": speakers,
        "source_ids": source_ids,
        "recipe": recipe,
    }
    if transcript:
        entry["transcript"] = transcript
    if job.bed is not None:
        entry["music_type"] = job.bed["family"]
    if job.snr_db is not None and job.kind in ("mix", "conversation"):
        entry["snr_db"] = recipe["snr_db"]
    if job.kind == "silence":
        entry["notes"] = "digitally silent clip: the pipeline must pass it through, D-014"
    return entry


def build_mixes(
    data_dir: Path,
    *,
    force: bool = False,
    progress: bool = True,
) -> Path:
    """Write every planned clip to `data_dir/mixes/` plus its index. Idempotent unless `force`."""
    mixes_dir = data_dir / "mixes"
    index_path = mixes_dir / INDEX_NAME
    if index_path.exists() and not force:
        if progress:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            print(f"mixes: already built ({len(existing['clips'])} clips) in {mixes_dir}")
        return index_path

    banks = {language: load_bank_index(data_dir, language) for language in ("en", "ar")}
    beds = load_music_index(data_dir)
    jobs = plan_jobs(banks, beds)
    entries = []
    for job in jobs:
        samples, recipe, sample_rate = render_job(job)
        relative = Path("mixes") / f"{job.id}.wav"
        write_clip(data_dir / relative, samples, sample_rate)
        entries.append(_entry_for(job, samples, recipe, sample_rate, relative))

    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps({"version": 1, "sample_rate": MIX_SR, "clips": entries}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    if progress:
        print(summarise(entries))
    return index_path


def load_index(data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / "mixes" / INDEX_NAME
    if not path.exists():
        raise FetchError(f"no mixes at {path}; run `python -m eval.mix --make`")
    return json.loads(path.read_text(encoding="utf-8"))["clips"]


def summarise(entries: Sequence[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
    total = sum(entry["duration_s"] for entry in entries)
    lines = [f"mixes: {len(entries)} clips, {total / 60:.1f} min"]
    for category in CATEGORIES:
        if counts.get(category, 0):
            lines.append(f"  {category:<20} {counts[category]:>3}")
    return "\n".join(lines)


# -- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.mix",
        description="Build the mixed, phone and control clips from the speech bank and the beds.",
    )
    parser.add_argument("--make", action="store_true", help="build the mixes")
    parser.add_argument("--stats", action="store_true", help="print what is already built and exit")
    parser.add_argument("--data-dir", help="override the data directory")
    parser.add_argument("--force", action="store_true", help="rebuild even if mixes exist")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir)
    try:
        if args.stats:
            print(summarise(load_index(data_dir)))
            return 0
        if not args.make:
            build_parser().print_help()
            return 0
        build_mixes(data_dir, force=args.force, progress=not args.quiet)
    except (FetchError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
