"""The reference pipeline: input in, cleaned audio out (T4).

This module is filled in step by step and always in the same direction, so a reader can line the
code up with `docs/tasks/T4-reference-pipeline.md`:

    probe → decode → chunk → separate → post-process → stitch → loudness → encode

**Step 4.3 (here): separate per preset, then blend.** The separator never replaces the signal; the
pipeline mixes the isolated voice back with the original at the preset's `blend`. That choice is
what makes "Gentle" possible at all — a separator confident enough to delete music is also
confident enough to delete a consonant, and the original track is the only thing that has that
consonant. `blend=1` returns the separated stem untouched; `blend=0` returns the input bit for bit,
which is also the cheapest way to prove the stage is wired correctly.

Blending is written as `original + (isolated - original) * blend` rather than
`original*(1-blend) + isolated*blend`: algebraically the same, but exactly zero correction when the
separator changed nothing, so a passthrough model cannot introduce rounding noise.
"""

from __future__ import annotations

import numpy as np

from .cancel import CancelToken
from .models.base import DEFAULT_CHUNK_MS, PRODUCT_SAMPLE_RATE, Separator, run_stream
from .presets import Preset, get_preset


class BlendError(Exception):
    """The two signals cannot be mixed: different lengths, or a blend outside [0, 1]."""


def blend(original: np.ndarray, isolated: np.ndarray, amount: float) -> np.ndarray:
    """Mix `isolated` over `original`. `amount=0` is the input, `amount=1` is the stem."""
    source = np.asarray(original, dtype=np.float32)
    stem = np.asarray(isolated, dtype=np.float32)
    if source.ndim != 1 or stem.ndim != 1:
        raise BlendError(f"blend takes mono signals, got {source.shape} and {stem.shape}")
    if source.size != stem.size:
        raise BlendError(
            f"blend needs the same length: original {source.size}, isolated {stem.size}"
        )
    if not 0.0 <= amount <= 1.0:
        raise BlendError(f"blend amount must be in [0, 1], got {amount}")

    # The ends are returned as-is so they are exact, not "x + 0*(y-x)" rounding.
    if amount <= 0.0:
        return source.copy()
    if amount >= 1.0:
        return stem.copy()

    difference = stem - source
    difference *= np.float32(amount)
    return source + difference


class SeparationStage:
    """Runs one separator over a buffer at the model's chunk, then blends per preset.

    `chunk_ms` is the *model's* chunk (480 ms for the DSP baseline, a native segment for a neural
    model — D-027), not the pipeline's 10 s file chunk: the model is fed what it was measured at.
    """

    def __init__(
        self,
        separator: Separator,
        preset: Preset | str = "balanced",
        *,
        chunk_ms: float = DEFAULT_CHUNK_MS,
    ) -> None:
        self.separator = separator
        self.preset = get_preset(preset) if isinstance(preset, str) else preset
        self.chunk_ms = chunk_ms

    def process(
        self,
        samples: np.ndarray,
        sample_rate: int = PRODUCT_SAMPLE_RATE,
        *,
        cancel: CancelToken | None = None,
    ) -> np.ndarray:
        """Separate the buffer, then blend the stem back with it. Length is preserved exactly."""
        audio = np.asarray(samples, dtype=np.float32)
        isolated = run_stream(
            self.separator, audio, sample_rate, chunk_ms=self.chunk_ms, cancel=cancel
        )
        return blend(audio, isolated, self.preset.blend)


def separate_and_blend(
    separator: Separator,
    samples: np.ndarray,
    sample_rate: int = PRODUCT_SAMPLE_RATE,
    *,
    preset: Preset | str = "balanced",
    chunk_ms: float = DEFAULT_CHUNK_MS,
    cancel: CancelToken | None = None,
) -> np.ndarray:
    """One-shot form of `SeparationStage` for callers that do not keep a stage around."""
    return SeparationStage(separator, preset, chunk_ms=chunk_ms).process(
        samples, sample_rate, cancel=cancel
    )
