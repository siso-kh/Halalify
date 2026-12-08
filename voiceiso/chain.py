"""The stages between decoded samples and a cleaned file, in one place (T4).

`voiceiso run` and the evaluation harness must not each own a copy of the chain, or the numbers in
`docs/reports/phase1-quality.md` would describe a copy of the product rather than the product. So
the chain is written once, here:

    chunk (10 s / 1 s) → separate + blend (preset) → post-process → stitch → loudness match

The two callers differ only in how the samples arrive. `run_file` pushes decoded blocks as ffmpeg
delivers them; `eval.product_pipeline.ProductPipeline` pushes the whole file at once. Both then
call `finish(reference)`, so they share the length rule (the stitcher is built for the input's
sample count), the whole-file loudness reference (the decoded input, not the cleaned stream), and
the preset/version resolution.

`total` is required because both callers know it before processing: the CLI from the probe, the
harness from `len(samples)`. Anything the decoder delivers past it is clipped away here, which is
codec framing, never the timeline.
"""

from __future__ import annotations

import numpy as np

from .audio.chunker import DEFAULT_CHUNK_MS as FILE_CHUNK_MS
from .audio.chunker import DEFAULT_OVERLAP_MS, StreamChunker, Stitcher
from .cancel import CancelToken
from .loudness import MAX_MATCH_BOOST_DB, match_gain_db
from .models.base import DEFAULT_CHUNK_MS, PRODUCT_SAMPLE_RATE, Separator
from .pipeline import separate_and_blend
from .postprocess import postprocess
from .presets import DEFAULT_PRESET, Preset, get_preset


class ChainError(Exception):
    """The chain was finished twice, or asked to match loudness without a reference."""


class SampleChain:
    """One file's cleaned samples: `push`/`flush` on the way in, then a single `finish`.

    `chunk_ms` is the *model's* chunk (480 ms for the DSP baseline, a native segment for a neural
    model — D-027); `file_chunk_ms`/`overlap_ms` are the pipeline's 10 s / 1 s walk. Keeping the two
    names distinct is deliberate: they answer different questions.
    """

    def __init__(
        self,
        separator: Separator,
        preset: Preset | str = DEFAULT_PRESET,
        *,
        total: int,
        sample_rate: int = PRODUCT_SAMPLE_RATE,
        chunk_ms: float = DEFAULT_CHUNK_MS,
        file_chunk_ms: float = FILE_CHUNK_MS,
        overlap_ms: float = DEFAULT_OVERLAP_MS,
        cancel: CancelToken | None = None,
        max_boost_db: float = MAX_MATCH_BOOST_DB,
    ) -> None:
        if total < 0:
            raise ValueError(f"total must be >= 0, got {total}")
        self.preset = preset
        self.level = get_preset(preset) if isinstance(preset, str) else preset
        self.sample_rate = sample_rate
        self.total = total
        self.chunk_ms = chunk_ms
        self.file_chunk_ms = file_chunk_ms
        self.overlap_ms = overlap_ms
        self.cancel = cancel
        #: Ceiling on the delivery's upward level match (D-029); 0 disables the boost entirely.
        self.max_boost_db = max_boost_db
        self._separator = separator
        self._chunker = StreamChunker(sample_rate, file_chunk_ms, overlap_ms)
        self._stitcher = Stitcher(total)
        #: How many file chunks have been cleaned (the CLI's progress counter).
        self.chunks = 0
        #: The last sample written; 0 until the first chunk.
        self.reached = 0
        #: The dB `finish` applied to match the reference's loudness; 0.0 until it runs.
        self.applied_gain_db = 0.0
        self._flushed = False
        self._finished = False

    def _require_open(self) -> None:
        if self._finished:
            raise ChainError("chain is already finished; build a new one for another file")

    def push(self, block: np.ndarray) -> list[tuple[int, int]]:
        """Clean whatever the next decoded block completes; returns the spans it cleaned."""
        self._require_open()
        spans: list[tuple[int, int]] = []
        for span, piece in self._chunker.feed(block):
            cleaned = self._clean(span, piece)
            if cleaned is not None:
                spans.append(cleaned)
        return spans

    def flush(self) -> list[tuple[int, int]]:
        """Clean the final partial window: call once, after the last `push`."""
        self._require_open()
        spans: list[tuple[int, int]] = []
        for span, piece in self._chunker.finish():
            cleaned = self._clean(span, piece)
            if cleaned is not None:
                spans.append(cleaned)
        self._flushed = True
        return spans

    def _clean(self, span: tuple[int, int], piece: np.ndarray) -> tuple[int, int] | None:
        """Clean one span, clipped to the promised length; `None` if it starts past the end."""
        start, stop = span
        if start >= self.total:
            return None
        stop = min(stop, self.total)
        if stop <= start:
            return None
        self.chunks += 1
        if self.cancel is not None:
            self.cancel.check()
        separated = separate_and_blend(
            self._separator,
            piece[: stop - start],
            self.sample_rate,
            preset=self.level,
            chunk_ms=self.chunk_ms,
            cancel=self.cancel,
        )
        self._stitcher.add((start, stop), postprocess(separated, self.sample_rate, self.level))
        self.reached = stop
        return start, stop

    def finish(
        self,
        reference: np.ndarray | None = None,
        *,
        loudness_match: bool = True,
        pad: bool = True,
    ) -> np.ndarray:
        """The cleaned stream, matched to `reference`'s loudness, exactly `total` samples long.

        The match is a delivery step, not an undo: it may cut freely (up to 24 dB) but boosts by at
        most `max_boost_db` (D-029), so a file whose music the separator removed stays quiet
        instead of being restored to its input level. `applied_gain_db` records what was applied,
        which is what bounds the difference between the separator's own attenuation and the level
        a listener receives.

        A caller that forgot `flush` gets the tail anyway: dropping it would be a dropout, which is
        the one thing the stitch exists to prevent. `loudness_match=False` is for a measurement that
        has to see the separator's own attenuation (the 4.10 plan); the product always matches.
        """
        self._require_open()
        if not self._flushed:
            self.flush()
        processed = self._stitcher.finish(pad=pad)
        if not loudness_match:
            self._finished = True
            return processed
        if reference is None:
            raise ChainError("loudness matching needs the decoded input as its reference")
        delta = match_gain_db(
            np.asarray(reference, dtype=np.float32),
            processed,
            self.sample_rate,
            boost_limit_db=self.max_boost_db,
        )
        self.applied_gain_db = delta
        self._finished = True
        return np.asarray(processed * np.float32(10.0 ** (delta / 20.0)), dtype=np.float32)
