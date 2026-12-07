"""The separator contract every engine in `voiceiso` implements (T3 step 3.1).

The app has to work on a phone, on audio that arrives in pieces: a decoder hands over a buffer,
the user scrubs, a file is longer than memory. So the contract is deliberately *per chunk*, not
per file:

    separator.separate(chunk, sample_rate) -> chunk of exactly the same length

Same length, sample for sample, because every downstream consumer (the harness, the player, the
export) assumes the output lines up with the input on one timeline. A model that needs context
keeps it internally between calls and exposes `reset()`; the runner calls `reset()` once at the
start of a stream so a separator is never contaminated by the previous file.

Why a protocol instead of a base class: the DSP baseline, a Demucs wrapper and an ONNX model share
nothing but this call, and a protocol lets each keep its own construction (weights, device,
segment size) without an inheritance ceremony. `run_stream` is the one place chunking is
implemented, so the harness and the app chunk identically.

Nothing here imports a model family or a second dependency: `voiceiso/models/dsp.py` is numpy only,
and the neural backends arrive behind this same protocol in T3 steps 3.3–3.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..cancel import CancelToken

#: The product rate: the app decodes to 48 kHz mono before it separates (D-012).
PRODUCT_SAMPLE_RATE = 48_000
#: How much audio one `separate` call normally gets. 480 ms is 23 040 samples at 48 kHz: enough
#: context for a short-time model, short enough that a scrub does not wait a second for audio.
DEFAULT_CHUNK_MS = 480.0


class SeparatorError(Exception):
    """A separator was given audio it cannot accept, or returned a chunk of the wrong shape."""


@dataclass(frozen=True)
class SeparatorSpec:
    """What a separator is, in the terms a benchmark table and a run config need."""

    name: str
    version: str
    #: Native rate, or None when the separator accepts any rate it is handed.
    sample_rate: int | None = None
    #: Algorithmic delay in milliseconds (0 for block models that see the whole chunk).
    latency_ms: float = 0.0
    note: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.name}:{self.version}"


@runtime_checkable
class Separator(Protocol):
    """Audio in, the same amount of audio out; state (if any) lives between calls."""

    spec: SeparatorSpec

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:  # pragma: no cover
        ...

    def reset(self) -> None:  # pragma: no cover
        ...


def _check_input(chunk: np.ndarray, sample_rate: int, spec: SeparatorSpec) -> np.ndarray:
    audio = np.asarray(chunk)
    if audio.ndim != 1:
        raise SeparatorError(
            f"{spec.name} takes mono audio, got shape {audio.shape}; mix down before separating"
        )
    if sample_rate <= 0:
        raise SeparatorError(f"sample_rate must be positive, got {sample_rate}")
    if spec.sample_rate is not None and sample_rate != spec.sample_rate:
        raise SeparatorError(
            f"{spec.name} runs at {spec.sample_rate} Hz, got {sample_rate} Hz; resample first"
        )
    if not np.issubdtype(audio.dtype, np.floating):
        raise SeparatorError(f"{spec.name} takes float samples, got {audio.dtype}")
    return np.ascontiguousarray(audio, dtype=np.float32)


def separate_chunk(separator: Separator, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
    """Validate the contract around one call: same length out, float32, finite.

    The length rule is checked rather than trusted: a separator that drops its tail would
    otherwise shift every later chunk and make the harness score misaligned audio.
    """
    audio = _check_input(chunk, sample_rate, separator.spec)
    result = np.asarray(separator.separate(audio, sample_rate), dtype=np.float32)
    if result.ndim != 1:
        raise SeparatorError(f"{separator.spec.name} returned shape {result.shape}, not mono")
    if result.size != audio.size:
        raise SeparatorError(
            f"{separator.spec.name} changed the length: {audio.size} samples in, "
            f"{result.size} out; the contract is same-length"
        )
    if not np.all(np.isfinite(result)):
        raise SeparatorError(f"{separator.spec.name} produced non-finite samples")
    return result


def run_stream(
    separator: Separator,
    samples: np.ndarray,
    sample_rate: int,
    *,
    chunk_ms: float = DEFAULT_CHUNK_MS,
    already_reset: bool = False,
    cancel: CancelToken | None = None,
) -> np.ndarray:
    """Run a separator over a whole stream in chunks, as the app would.

    Chunk size is part of the measured configuration: a model whose quality depends on how much
    audio it sees at once must be benchmarked at the size the app will use, not at its favourite.

    `cancel` is polled between model chunks, which is the finest granularity a model call allows:
    a stop is honoured within one chunk instead of after the file.
    """
    audio = _check_input(samples, sample_rate, separator.spec)
    chunk = max(1, int(round(sample_rate * chunk_ms / 1000.0)))
    if not already_reset:
        separator.reset()
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32)
    output = np.empty_like(audio)
    for start in range(0, audio.size, chunk):
        if cancel is not None:
            cancel.check()
        stop = min(audio.size, start + chunk)
        output[start:stop] = separate_chunk(separator, audio[start:stop], sample_rate)
    return output
