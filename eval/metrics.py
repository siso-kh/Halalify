"""The harness's measurements, as pure functions of two signals (T2 step 2.2).

Each metric answers one line of the work statement's acceptance table, and each is written so it
can be checked against a signal whose answer is known before it is ever pointed at a model:

* **Music attenuation** — how much quieter the signal came out. On a music-only clip that number
  *is* the removal quality, because there is nothing else in the clip to remove.
* **Speech preservation** — the same level change on a speech-only clip, where it must be ~0 dB.
  Priority 1 in the work statement is speech clarity, so a separator that scores well by turning
  everything down is caught here rather than celebrated.
* **Artifacts** — clipping, DC offset, dropouts and newly introduced level jumps. These are the
  proxies for "no cuts/gaps" (priority 2): a dropout is audio that was present in the input and
  missing from the output while somebody was talking, and a level jump is a discontinuity the
  separator introduced.
* **RTF** — wall time over audio duration, reported per clip and as a percentile.

Everything is level-based and frame-based on purpose: the numbers must be explainable by hand
from a sine wave, and they must be comparable between clips of different length.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: dBFS floor for digital silence, so a silent clip reports -120 dB instead of -inf.
SILENCE_FLOOR_DBFS = -120.0
#: Level integration frame. 400 ms is the window the acceptance table names.
INTEGRATION_MS = 400.0
#: Frame for event detection: fine enough to see a cut, coarse enough to ignore one period.
EVENT_FRAME_MS = 10.0
#: A frame counts as "somebody is talking" above this level; below it a gap is just quiet.
VOICED_DBFS = -45.0
#: Output this far below a voiced input frame is a hole in the audio.
DROPOUT_DB = 30.0
#: ...but a short one can be a natural stop consonant, so a dropout has to last this long.
DROPOUT_MIN_MS = 60.0
#: A level step this large, present in the output and absent from the input, is a splice.
JUMP_DB = 20.0


def rms(samples: np.ndarray) -> float:
    """Root-mean-square of a signal, in sample units."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def level_db(samples: np.ndarray) -> float:
    """Level in dBFS, floored: digital silence is -120 dB, never minus infinity."""
    if samples.size == 0:
        return SILENCE_FLOOR_DBFS
    return max(20.0 * float(np.log10(max(rms(samples), 1e-6))), SILENCE_FLOOR_DBFS)


def level_change_db(source: np.ndarray, result: np.ndarray) -> float:
    """`result` relative to `source` in dB: negative is quieter, 0 is untouched.

    This is the single number behind both attenuation and speech preservation; the two named
    helpers below only fix the sign so a report cannot flip it by accident.
    """
    return level_db(result) - level_db(source)


def attenuation_db(source: np.ndarray, result: np.ndarray) -> float:
    """How much was removed, positive when the output is quieter (music-only clips)."""
    return -level_change_db(source, result)


def preservation_db(source: np.ndarray, result: np.ndarray) -> float:
    """Gain applied to a speech-only clip; the target is 0 dB within ±0.3 dB."""
    return level_change_db(source, result)


# -- framing -----------------------------------------------------------------


def _frame_lengths(sample_rate: int, frame_ms: float) -> int:
    length = int(round(sample_rate * frame_ms / 1000.0))
    if length < 1:
        raise ValueError(f"frame of {frame_ms} ms is shorter than one sample at {sample_rate} Hz")
    return length


def frame_levels_db(samples: np.ndarray, sample_rate: int, frame_ms: float = EVENT_FRAME_MS) -> np.ndarray:
    """Level of every non-overlapping frame, in dBFS.

    Frames rather than a whole-file RMS, because a separator that mutes one second of a minute
    barely changes the file's level while being exactly the failure this app must not have.
    """
    length = _frame_lengths(sample_rate, frame_ms)
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size < length:
        return np.array([level_db(samples)], dtype=np.float64)
    count = samples.size // length
    frames = samples[: count * length].reshape(count, length).astype(np.float64)
    levels = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=1)), 1e-6))
    return np.maximum(levels, SILENCE_FLOOR_DBFS)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of every run of True, so an event can be measured in milliseconds."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return [(int(start), int(stop - start)) for start, stop in zip(edges[::2], edges[1::2])]


def dropout_events(
    source: np.ndarray,
    result: np.ndarray,
    sample_rate: int,
    *,
    voiced_dbfs: float = VOICED_DBFS,
    drop_db: float = DROPOUT_DB,
    min_ms: float = DROPOUT_MIN_MS,
    frame_ms: float = EVENT_FRAME_MS,
) -> tuple[int, float]:
    """(count, longest seconds) of holes the separator opened where the input had sound.

    Only voiced input frames count, and only runs at least `min_ms` long: a stop consonant is a
    short quiet stretch, while a cut is a long one. Requiring both conditions is what keeps this
    metric from punishing normal speech.
    """
    before = frame_levels_db(source, sample_rate, frame_ms)
    after = frame_levels_db(result, sample_rate, frame_ms)
    usable = min(len(before), len(after))
    before, after = before[:usable], after[:usable]
    holes = (before > voiced_dbfs) & ((before - after) >= drop_db)
    runs = [(start, length) for start, length in _runs(holes) if length * frame_ms >= min_ms]
    longest = max((length * frame_ms for _, length in runs), default=0.0)
    return len(runs), round(longest / 1000.0, 3)


def discontinuity_events(
    source: np.ndarray,
    result: np.ndarray,
    sample_rate: int,
    *,
    jump_db: float = JUMP_DB,
    frame_ms: float = EVENT_FRAME_MS,
) -> int:
    """Level steps the separator *introduced* — the audible click a bad stitch leaves behind.

    The comparison is a difference of differences: a jump the input already had (a cymbal hit, a
    plosive) is not an artifact, while a jump of the same size that only exists in the output is.
    """
    before = frame_levels_db(source, sample_rate, frame_ms)
    after = frame_levels_db(result, sample_rate, frame_ms)
    usable = min(len(before), len(after))
    if usable < 2:
        return 0
    source_steps = np.abs(np.diff(before[:usable]))
    result_steps = np.abs(np.diff(after[:usable]))
    introduced = (result_steps - source_steps) >= jump_db
    return int(np.count_nonzero(introduced))


# -- waveforms ---------------------------------------------------------------


def clipping_ratio(samples: np.ndarray, *, full_scale: float = 1.0) -> float:
    """Fraction of samples pinned at full scale: a hard, irrecoverable distortion."""
    if samples.size == 0:
        return 0.0
    return float(np.mean(np.abs(samples) >= full_scale))


def clipped_samples(samples: np.ndarray, *, full_scale: float = 1.0) -> int:
    return int(np.count_nonzero(np.abs(samples) >= full_scale))


def peak(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0
    return float(np.max(np.abs(samples)))


def dc_offset(samples: np.ndarray) -> float:
    """Mean sample value: a bias that eats headroom and thumps on start and stop."""
    if samples.size == 0:
        return 0.0
    return float(np.mean(samples, dtype=np.float64))


def rtf(elapsed_seconds: float, audio_seconds: float) -> float:
    """Real-time factor: below 1 is faster than playback. Undefined for an empty clip."""
    if audio_seconds <= 0:
        raise ValueError("cannot compute a real-time factor for zero-duration audio")
    return float(elapsed_seconds) / float(audio_seconds)


@dataclass(frozen=True)
class Artifacts:
    """The artifact proxies, all of which a passthrough must report as zero."""

    clipping_ratio: float
    clipped_samples: int
    peak: float
    dc_offset: float
    dropouts: int
    longest_dropout_s: float
    discontinuities: int

    @property
    def any(self) -> bool:
        return bool(
            self.clipped_samples or self.dropouts or self.discontinuities or abs(self.dc_offset) > 0.01
        )


def artifacts(
    source: np.ndarray,
    result: np.ndarray,
    sample_rate: int,
    *,
    full_scale: float = 1.0,
) -> Artifacts:
    """Every artifact proxy for one (input, output) pair, in one pass."""
    dropouts, longest = dropout_events(source, result, sample_rate)
    return Artifacts(
        clipping_ratio=round(clipping_ratio(result, full_scale=full_scale), 6),
        clipped_samples=clipped_samples(result, full_scale=full_scale),
        peak=round(peak(result), 6),
        dc_offset=round(dc_offset(result), 6),
        dropouts=dropouts,
        longest_dropout_s=longest,
        discontinuities=discontinuity_events(source, result, sample_rate),
    )


@dataclass(frozen=True)
class ClipMetrics:
    """Everything the harness knows about one clip's output, before WER."""

    samples_in: int
    samples_out: int
    duration_s: float
    level_change_db: float
    peak_in: float
    artifacts: Artifacts

    @property
    def length_equal(self) -> bool:
        """A separator must not change the timeline: same number of samples in and out."""
        return self.samples_in == self.samples_out

    @property
    def attenuation_db(self) -> float:
        return -self.level_change_db

    @property
    def preservation_db(self) -> float:
        return self.level_change_db


def analyse(source: np.ndarray, result: np.ndarray, sample_rate: int) -> ClipMetrics:
    """All the level and artifact numbers for one clip, measured against its own input."""
    return ClipMetrics(
        samples_in=int(source.size),
        samples_out=int(result.size),
        duration_s=round(float(source.size) / sample_rate, 3) if sample_rate else 0.0,
        level_change_db=round(level_change_db(source, result), 3),
        peak_in=round(peak(source), 6),
        artifacts=artifacts(source, result, sample_rate),
    )
