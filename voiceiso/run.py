"""One run: a file in, a cleaned file out (T4 step 4.8).

This is where the stages built one at a time become a product:

    probe → decode (streaming) → chunk (10 s / 1 s) → separate + blend → post-process
          → stitch → loudness match → encode (or remux beside the original picture)

Three rules shape the code:

* **nothing is written until the end.** The destination (and its `<dest>.part`) only appears once
  every chunk has been processed, so a cancelled or failed run leaves no file to mistake for a
  finished one. There is no intermediate audio file at all: the stream lives in memory.
* **cancellation is checked between chunks**, and the model inner loop polls the same token between
  its own 480 ms chunks. A stop therefore lands promptly and unwinds through the same path a
  failure would.
* **the length is the input's.** `total` comes from the probe and the stitcher is created for
  exactly that many samples; the decoder's framing difference (a few samples either way) is trimmed
  or padded at the end, never the timeline.

Loudness is matched over the whole file, not per chunk: a per-chunk correction would pump the level
at every seam. That means the decoded input and the processed stream are both held in memory — a
ten-minute call is ~115 MB each, which is the price of a correct whole-file measurement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio.chunker import StreamChunker, Stitcher
from .audio.decode import decoded_seconds, iter_decoded
from .audio.probe import probe
from .cancel import CancelToken
from .errors import OutputExists, UnsupportedInput
from .loudness import match_loudness
from .models.base import PRODUCT_SAMPLE_RATE, Separator
from .output import (
    DEFAULT_BIT_DEPTH,
    SUPPORTED_OUTPUT_SUFFIXES,
    OutputInfo,
    encode,
    inspect_output,
)
from .pipeline import separate_and_blend
from .postprocess import postprocess
from .presets import DEFAULT_PRESET, PRESET_VERSION, get_preset
from .progress import ProgressReporter
from .video import SUPPORTED_VIDEO_SUFFIXES, remux_samples


@dataclass(frozen=True)
class RunResult:
    """What a finished run produced, for the CLI's summary and for tests."""

    input: Path
    destination: Path
    preset: str
    preset_version: int
    model: str
    sample_rate: int
    sample_count: int
    chunks: int
    duration_s: float
    output: OutputInfo

    def as_dict(self) -> dict[str, object]:
        """The `--json` summary: what was made, from what, with which preset and model."""
        return {
            "input": str(self.input),
            "output": str(self.destination),
            "preset": self.preset,
            "preset_version": self.preset_version,
            "model": self.model,
            "sample_rate": self.sample_rate,
            "sample_count": self.sample_count,
            "duration_s": round(self.duration_s, 6),
            "chunks": self.chunks,
            "output_info": self.output.as_dict(),
        }


def _fit_span(
    span: tuple[int, int], block: np.ndarray, total: int
) -> tuple[tuple[int, int], np.ndarray] | None:
    """Clip a decoded span to the promised length; None when it starts past the end."""
    start, stop = span
    if start >= total:
        return None
    stop = min(stop, total)
    return (start, stop), block[: stop - start]


def _fit_length(audio: np.ndarray, total: int) -> np.ndarray:
    """Trim or zero-pad the final stream to the input's length (codec framing only)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == total:
        return np.ascontiguousarray(audio)
    if audio.size > total:
        return np.ascontiguousarray(audio[:total])
    padded = np.zeros(total, dtype=np.float32)
    padded[: audio.size] = audio
    return padded


def run_file(
    source: str | Path,
    destination: str | Path,
    *,
    separator: Separator,
    preset: str = DEFAULT_PRESET,
    progress: ProgressReporter | None = None,
    cancel: CancelToken | None = None,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    overwrite: bool = False,
) -> RunResult:
    """Clean `source` into `destination`; raises `Cancelled` (exit 130) if stopped.

    The destination decides the output kind: `.wav`/`.mp3` keep the cleaned audio alone (so a video
    input can be turned into an audio-only file), while `.mp4`/`.m4v`/`.mov`/`.webm` require a video
    input and keep its picture, copied unchanged.
    """
    started = time.monotonic()
    token = cancel if cancel is not None else CancelToken()
    info = probe(source)
    level = get_preset(preset)
    dest = Path(destination)
    suffix = dest.suffix.lower()

    video_output = suffix in SUPPORTED_VIDEO_SUFFIXES
    if video_output:
        if not info.has_video:
            raise UnsupportedInput(
                f"{suffix} keeps a picture, but {info.path.name} has no video stream; "
                f"use .wav or .mp3 for an audio file"
            )
    elif suffix not in SUPPORTED_OUTPUT_SUFFIXES:
        raise UnsupportedInput(
            f"{suffix or 'no extension'} is not an output format; expected one of: "
            f"{', '.join(sorted(SUPPORTED_OUTPUT_SUFFIXES | SUPPORTED_VIDEO_SUFFIXES))}"
        )
    if dest.exists() and not overwrite:
        raise OutputExists(f"{dest} already exists; pass --overwrite to replace it")

    token.check()

    total = decoded_seconds(info)
    rate = PRODUCT_SAMPLE_RATE
    total_s = total / rate
    chunker = StreamChunker(rate)
    stitcher = Stitcher(total)
    #: The decoded input, kept whole for the loudness reference at the end.
    original = np.zeros(total, dtype=np.float32)
    decoded = 0
    chunks = 0

    def process(span: tuple[int, int], block: np.ndarray) -> int:
        """Clean one file chunk and stitch it; returns the span's end (0 when clipped away)."""
        nonlocal chunks
        clipped = _fit_span(span, block, total)
        if clipped is None:
            return 0
        start, stop = clipped[0]
        chunk = clipped[1]
        chunks += 1
        token.check()
        separated = separate_and_blend(separator, chunk, rate, preset=level, cancel=token)
        stitcher.add((start, stop), postprocess(separated, rate, level))
        return stop

    for block in iter_decoded(info.path, sample_rate=rate):
        if decoded < total:
            take = min(block.size, total - decoded)
            original[decoded : decoded + take] = block[:take]
            decoded += take
        for span, piece in chunker.feed(block):
            reached = process(span, piece)
            if reached and progress is not None:
                progress.chunk(chunks, reached / rate, total_s)
        token.check()

    for span, piece in chunker.finish():
        reached = process(span, piece)
        if reached and progress is not None:
            progress.chunk(chunks, reached / rate, total_s)

    token.check()
    processed = stitcher.finish(pad=True)
    reference = original[:decoded] if decoded < total else original
    cleaned = _fit_length(match_loudness(reference, processed, rate), total)

    if video_output:
        remux_samples(cleaned, rate, info.path, dest)
    else:
        encode(cleaned, rate, dest, bit_depth=bit_depth)

    output = inspect_output(dest)
    if progress is not None:
        progress.done(output=str(dest), sample_count=total, chunks=chunks)
    return RunResult(
        input=info.path,
        destination=dest,
        preset=level.name,
        preset_version=PRESET_VERSION,
        model=separator.spec.id,
        sample_rate=rate,
        sample_count=total,
        chunks=chunks,
        duration_s=total_s,
        output=output,
    )
