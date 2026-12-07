"""Telling a caller how far a run has got (T4 step 4.8).

Two audiences, two formats, one event stream:

* a human watching a terminal gets `[ 42.9%]  15.00/ 35.00 s`, one line per chunk;
* a program gets one JSON object per line (`--progress json`): `{"event": "chunk", ...}`, then a
  final `{"event": "done", ...}`. Line-delimited JSON rather than one array, because a reader has
  to see progress *as it happens*, not after the run ends.

Progress goes to stderr by default. stdout belongs to the result (the `probe` summary, a run's
output path), and mixing the two makes `voiceiso run ... | jq` unusable.

Percentages are derived from audio processed, not from wall-clock time: they never run backwards
when a chunk takes longer than the last one, and a cancelled or failed run cannot report 100 %.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from typing import TextIO

MODES = ("human", "json")


@dataclass(frozen=True)
class ChunkEvent:
    """One chunk finished. `percent` is audio-based and clamped to [0, 100]."""

    chunk: int
    processed_s: float
    total_s: float
    percent: float

    def as_dict(self) -> dict[str, object]:
        return {
            "event": "chunk",
            "chunk": self.chunk,
            "processed_s": round(self.processed_s, 3),
            "total_s": round(self.total_s, 3),
            "percent": round(self.percent, 1),
        }


@dataclass
class ProgressReporter:
    """Writes progress events to `stream` (stderr unless a caller passes its own)."""

    mode: str = "human"
    stream: TextIO | None = field(default=None)
    chunks: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"progress mode must be one of {MODES}, got {self.mode!r}")
        if self.stream is None:
            self.stream = sys.stderr

    def _write(self, line: str) -> None:
        assert self.stream is not None
        self.stream.write(line + "\n")
        self.stream.flush()

    def chunk(self, index: int, processed_s: float, total_s: float) -> None:
        """Report that chunk `index` (1-based) is finished."""
        percent = 0.0 if total_s <= 0 else min(100.0, max(0.0, 100.0 * processed_s / total_s))
        event = ChunkEvent(chunk=index, processed_s=processed_s, total_s=total_s, percent=percent)
        self.chunks = max(self.chunks, index)
        if self.mode == "json":
            self._write(json.dumps(event.as_dict()))
        else:
            self._write(f"[{percent:5.1f}%] {processed_s:7.2f}/{total_s:7.2f} s")

    def done(self, *, output: str, sample_count: int, chunks: int) -> None:
        """The run finished and its file is in place; `chunks` is how many were processed."""
        self.chunks = max(self.chunks, chunks)
        if self.mode == "json":
            self._write(
                json.dumps(
                    {
                        "event": "done",
                        "output": output,
                        "sample_count": sample_count,
                        "chunks": chunks,
                    }
                )
            )
        else:
            self._write(f"done: {output}")
