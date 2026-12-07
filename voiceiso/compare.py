"""A/B listening: is the cleaned file actually better? (T4 step 4.9)

Two things corrupt that judgement if they are not handled, so they are handled here:

* **level.** A file that is 3 dB louder wins a casual comparison. Side B is matched to side A's
  integrated loudness with the same BS.1770 measurement the pipeline uses, before any segment is
  written, so a switch changes the sound and not the volume.
* **memory.** Long stretches turn an A/B test into a memory test. `--segment` alternates every few
  seconds (4 s by default) and takes both sides from the *same* timeline position, so the same word
  is heard both ways.

Durations are reported rather than enforced: comparing two files that differ in length is
legitimate, but the difference is exactly what would make a comparison misleading, so `--json`
carries it and the human output prints it. The alternating file stops at the shorter of the two, so
every A segment has its B counterpart.

The A/B file is written with the regular encoder: WAV for exact listening, MP3 for a phone.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio.decode import decode
from .audio.probe import AudioInfo, probe
from .errors import VoiceIsoError
from .loudness import integrated_lufs, match_loudness
from .models.base import PRODUCT_SAMPLE_RATE
from .output import encode

#: Seconds per side. Short enough to compare the same phrase, long enough to hear the music.
DEFAULT_SEGMENT_S = 4.0
#: Beyond this the two files no longer line up and the A/B is comparing different words.
DURATION_MATCH_S = 0.10


class CompareError(VoiceIsoError):
    """The comparison cannot be made as asked."""

    exit_code = 1


@dataclass(frozen=True)
class CompareResult:
    """Both sides described, plus the deltas a listener should know about."""

    original: AudioInfo
    cleaned: AudioInfo
    original_lufs: float
    cleaned_lufs: float
    duration_delta_s: float
    ab_path: Path | None = None
    ab_sample_count: int = 0

    @property
    def loudness_delta_lu(self) -> float:
        """How much louder the cleaned file is *before* matching (positive = louder)."""
        return self.cleaned_lufs - self.original_lufs

    @property
    def durations_match(self) -> bool:
        return abs(self.duration_delta_s) <= DURATION_MATCH_S

    def as_dict(self) -> dict[str, object]:
        return {
            "original": {
                "path": str(self.original.path),
                "duration_s": round(self.original.duration_s, 6),
                "sample_rate": self.original.sample_rate,
                "channels": self.original.channels,
                "lufs": round(self.original_lufs, 2),
            },
            "cleaned": {
                "path": str(self.cleaned.path),
                "duration_s": round(self.cleaned.duration_s, 6),
                "sample_rate": self.cleaned.sample_rate,
                "channels": self.cleaned.channels,
                "lufs": round(self.cleaned_lufs, 2),
            },
            "loudness_delta_lu": round(self.loudness_delta_lu, 2),
            "duration_delta_s": round(self.duration_delta_s, 6),
            "durations_match": self.durations_match,
            "ab_output": str(self.ab_path) if self.ab_path is not None else None,
            "ab_sample_count": self.ab_sample_count,
        }


def alternating(
    original: np.ndarray,
    cleaned: np.ndarray,
    sample_rate: int = PRODUCT_SAMPLE_RATE,
    *,
    segment_s: float = DEFAULT_SEGMENT_S,
) -> np.ndarray:
    """`original`, `cleaned`, `original`, `cleaned` … from the same offsets, level-matched.

    Both sides are cut from the same position and the result stops at the shorter file, so a switch
    never moves the listener to a different part of the recording.
    """
    first = np.asarray(original, dtype=np.float32)
    second = np.asarray(cleaned, dtype=np.float32)
    if first.ndim != 1 or second.ndim != 1:
        raise CompareError(f"compare takes mono audio, got {first.shape} and {second.shape}")
    if segment_s <= 0:
        raise CompareError(f"segment must be positive, got {segment_s} s")

    limit = min(first.size, second.size)
    if limit == 0:
        raise CompareError("one of the files has no audio to compare")
    # Level-match on the whole files, not the truncated window: the measurement is of the material,
    # and cutting first would make a loud tail decide the gain for a quiet head.
    matched = match_loudness(first, second, sample_rate)[:limit]

    segment = max(1, int(round(sample_rate * segment_s)))
    pieces: list[np.ndarray] = []
    for start in range(0, limit, segment):
        stop = min(limit, start + segment)
        pieces.append(first[start:stop])
        pieces.append(matched[start:stop])
    return np.concatenate(pieces)


def compare(
    original: str | Path,
    cleaned: str | Path,
    *,
    output: str | Path | None = None,
    segment_s: float = DEFAULT_SEGMENT_S,
    sample_rate: int = PRODUCT_SAMPLE_RATE,
) -> CompareResult:
    """Measure both files, and optionally write the alternating A/B file.

    Raises the same `VoiceIsoError` subclasses as `probe`/`decode` for missing, unsupported or
    corrupt inputs, so the CLI needs no separate error handling.
    """
    first = probe(original)
    second = probe(cleaned)
    before = decode(first.path, sample_rate=sample_rate)
    after = decode(second.path, sample_rate=sample_rate)

    ab_path: Path | None = None
    ab_samples = 0
    if output is not None:
        mixed = alternating(before, after, sample_rate, segment_s=segment_s)
        ab_samples = int(mixed.size)
        ab_path = encode(mixed, sample_rate, Path(output))

    return CompareResult(
        original=first,
        cleaned=second,
        original_lufs=integrated_lufs(before, sample_rate),
        cleaned_lufs=integrated_lufs(after, sample_rate),
        duration_delta_s=second.duration_s - first.duration_s,
        ab_path=ab_path,
        ab_sample_count=ab_samples,
    )


def describe(result: CompareResult) -> str:
    """Human-readable summary for `voiceiso compare`."""
    lines = [
        f"original: {result.original.path.name:<28} {result.original.duration_s:7.3f} s  "
        f"{result.original.sample_rate} Hz "
        f"{'mono' if result.original.channels == 1 else 'stereo'}  "
        f"{result.original_lufs:6.1f} LUFS",
        f"cleaned:  {result.cleaned.path.name:<28} {result.cleaned.duration_s:7.3f} s  "
        f"{result.cleaned.sample_rate} Hz "
        f"{'mono' if result.cleaned.channels == 1 else 'stereo'}  "
        f"{result.cleaned_lufs:6.1f} LUFS",
        f"level:    {result.loudness_delta_lu:+.1f} LU (cleaned vs original before matching)",
        f"length:   {result.duration_delta_s:+.3f} s"
        + ("" if result.durations_match else "  <- the two files do not line up"),
    ]
    if result.ab_path is not None:
        lines.append(f"A/B:      {result.ab_path}  (alternating, level-matched, {result.ab_sample_count} samples)")
    return "\n".join(lines)
