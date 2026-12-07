"""File-level chunking and overlap-add stitching (T4 step 4.2, F2).

Two chunk sizes exist in the pipeline and they are not the same question:

* the **model** chunk (480 ms, or a neural model's native 7.8 s segment — D-027) is what a
  separator is allowed to see at once;
* the **file** chunk is how the pipeline walks a long recording: 10 s with 1 s of overlap, so a
  boundary lands in a cross-fade instead of a step, and the separator on either side of it still
  has a second of shared context to work from.

The stitch is the part worth being careful about. The textbook form is `a*w + b*(1-w)`, which is
algebraically right and numerically lossy. Here it is written as

    out += (b - out) * t

which is the same curve, but *bit-exact when nothing was separated*: if `b` equals `out`, the
correction is exactly zero and the sample is untouched. That is what makes "chunk it, stitch it,
get the file back" a testable identity rather than a tolerance, and it is the property F2 leans on
when it says the output length equals the input length.

Edges are deliberately not faded: the first chunk's head and the last chunk's tail are the file's
own first and last samples, and weighting them down would attenuate real audio at both ends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from ..models.base import PRODUCT_SAMPLE_RATE

#: The pipeline's chunk: long enough that model start-up is amortised, short enough to stream.
DEFAULT_CHUNK_MS = 10_000.0
#: The cross-fade between two file chunks. Also the context each chunk shares with the next.
DEFAULT_OVERLAP_MS = 1_000.0


class ChunkError(Exception):
    """Chunks were stitched out of order, past the end, or not all of them arrived."""


@dataclass(frozen=True)
class ChunkGrid:
    """The spans a stream is cut into: `total` samples, `chunk_ms` long, `overlap_ms` shared.

    Every chunk after the first overlaps its predecessor by at least `overlap`; the last one is
    shortened to end exactly at `total`, so nothing is invented and nothing is dropped.
    """

    total: int
    sample_rate: int = PRODUCT_SAMPLE_RATE
    chunk_ms: float = DEFAULT_CHUNK_MS
    overlap_ms: float = DEFAULT_OVERLAP_MS

    def __post_init__(self) -> None:
        if self.total < 0:
            raise ChunkError(f"total must be >= 0, got {self.total}")
        if self.sample_rate <= 0:
            raise ChunkError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.overlap_ms <= 0:
            raise ChunkError("overlap must be positive; without it the stitch has a step")
        if self.chunk_ms <= self.overlap_ms:
            raise ChunkError(
                f"chunk must be longer than the overlap, got {self.chunk_ms:g} ms "
                f"<= {self.overlap_ms:g} ms"
            )

    @property
    def frame(self) -> int:
        """Samples per full chunk."""
        return max(1, int(round(self.sample_rate * self.chunk_ms / 1000.0)))

    @property
    def overlap(self) -> int:
        """Samples shared by two neighbouring chunks."""
        return max(1, int(round(self.sample_rate * self.overlap_ms / 1000.0)))

    @property
    def hop(self) -> int:
        """Samples advanced per chunk (frame minus overlap)."""
        return self.frame - self.overlap

    def spans(self) -> tuple[tuple[int, int], ...]:
        """Half-open `[start, stop)` spans covering `[0, total)` in order."""
        if self.total == 0:
            return ()
        spans: list[tuple[int, int]] = []
        start = 0
        while start + self.frame < self.total:
            spans.append((start, start + self.frame))
            start += self.hop
        spans.append((start, self.total))
        return tuple(spans)

    def blocks(self, samples: np.ndarray) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
        """Pair each span with its slice of `samples`."""
        audio = np.asarray(samples)
        if audio.ndim != 1:
            raise ChunkError(f"chunking takes mono audio, got shape {audio.shape}")
        if audio.size != self.total:
            raise ChunkError(f"grid covers {self.total} samples, audio has {audio.size}")
        for span in self.spans():
            yield span, audio[span[0] : span[1]]


def fade_weights(length: int) -> np.ndarray:
    """The cross-fade curve: a linear ramp sampled at bin midpoints, so it never hits 0 or 1.

    Midpoints keep the curve symmetric (chunk A fades out exactly as chunk B fades in) and leave
    no sample fully owned by either side, which is what keeps the sum at unity.
    """
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    return ((np.arange(length, dtype=np.float32) + 0.5) / np.float32(length)).astype(np.float32)


class Stitcher:
    """Overlap-add a stream back together, in timeline order.

    Usage: `Stitcher(total)`, then `add(span, block)` per span as results arrive, then `finish()`.
    Adding out of order or leaving a hole raises `ChunkError` instead of producing silent audio,
    because a gap in the output is a bug the listener would hear as a dropout (F7).
    """

    def __init__(self, total: int) -> None:
        if total < 0:
            raise ChunkError(f"total must be >= 0, got {total}")
        self.total = total
        self._out = np.zeros(total, dtype=np.float32)
        self._written = 0

    @property
    def written(self) -> int:
        """How many samples are final (a later chunk may still overlap them)."""
        return self._written

    def add(self, span: tuple[int, int], block: np.ndarray) -> None:
        start, stop = span
        audio = np.asarray(block, dtype=np.float32).ravel()
        if audio.size != stop - start:
            raise ChunkError(
                f"span {span} is {stop - start} samples, block has {audio.size}"
            )
        if start > self._written:
            raise ChunkError(
                f"chunk starting at {start} leaves a {start - self._written}-sample gap"
            )
        if stop > self.total:
            raise ChunkError(f"chunk ends at {stop}, past the stream's {self.total} samples")

        shared = min(audio.size, self._written - start) if self._written > start else 0
        if shared > 0:
            region = self._out[start : start + shared]
            weights = fade_weights(shared)
            # out += (new - out) * t: same curve as a*w + b*(1-w), but exactly 0 when new == out.
            region += (audio[:shared] - region) * weights
        if audio.size > shared:
            self._out[start + shared : stop] = audio[shared:]
        self._written = max(self._written, stop)

    def finish(self, *, pad: bool = False) -> np.ndarray:
        """The stitched stream. Refuses to return a partial file.

        `pad=True` is for the one honest shortfall: the decoder delivered fewer samples than the
        container's duration promised (codec framing). The tail stays silence rather than being
        invented, and every other gap still raises — a hole in the middle is a bug.
        """
        if self._written < self.total and not pad:
            raise ChunkError(
                f"stitch is incomplete: {self._written} of {self.total} samples were written"
            )
        return self._out


def stitch(
    grid: ChunkGrid, blocks: Iterator[tuple[tuple[int, int], np.ndarray]]
) -> np.ndarray:
    """Convenience: stitch every `(span, block)` a `ChunkGrid` yields."""
    stitcher = Stitcher(grid.total)
    for span, block in blocks:
        stitcher.add(span, block)
    return stitcher.finish()


class StreamChunker:
    """The same 10 s / 1 s grid, for audio that is still arriving.

    A decoder cannot say how long a file is before it has decoded it, so the pipeline cannot build
    a `ChunkGrid(total)`. This holds a buffer instead: emit a full window as soon as `frame` samples
    are available, slide forward by `hop`, and emit the final partial window from `finish()`. The
    spans are identical to `ChunkGrid`'s for the same total — tested — which is what lets the
    streaming path share the stitcher and its exactness guarantees.

    A final window that adds no new samples (the tail is entirely inside the previous chunk's
    overlap) is dropped rather than reprocessed.
    """

    def __init__(
        self,
        sample_rate: int = PRODUCT_SAMPLE_RATE,
        chunk_ms: float = DEFAULT_CHUNK_MS,
        overlap_ms: float = DEFAULT_OVERLAP_MS,
    ) -> None:
        grid = ChunkGrid(total=0, sample_rate=sample_rate, chunk_ms=chunk_ms, overlap_ms=overlap_ms)
        self.sample_rate = sample_rate
        self.frame = grid.frame
        self.hop = grid.hop
        self.overlap = grid.overlap
        self._buffer = np.zeros(0, dtype=np.float32)
        self._base = 0
        self._emitted_end = 0

    def feed(self, block: np.ndarray) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
        """Consume the next decoded block, yielding every window it completes."""
        audio = np.asarray(block, dtype=np.float32)
        if audio.ndim != 1:
            raise ChunkError(f"chunking takes mono audio, got shape {audio.shape}")
        if audio.size:
            self._buffer = (
                np.concatenate([self._buffer, audio]) if self._buffer.size else audio.copy()
            )
        while self._buffer.size >= self.frame:
            span = (self._base, self._base + self.frame)
            yield span, self._buffer[: self.frame].copy()
            self._emitted_end = span[1]
            self._buffer = self._buffer[self.hop :]
            self._base += self.hop

    def finish(self) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
        """Yield the last partial window, if it carries samples the previous one did not."""
        stop = self._base + self._buffer.size
        if self._buffer.size and stop > self._emitted_end:
            span = (self._base, stop)
            yield span, self._buffer.copy()
            self._emitted_end = stop
        self._buffer = np.zeros(0, dtype=np.float32)
