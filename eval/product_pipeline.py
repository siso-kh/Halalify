"""Harness adapter: the *product* chain at one sensitivity level, behind `Pipeline`.

The harness already scores `run(samples, sr) -> samples` (T2). This adapter makes that call mean
"what `voiceiso run` would produce": 10 s file chunks with 1 s overlap, the separator at its own
480 ms chunk, blend per preset, post-process, stitch, then whole-file loudness matching.

Why not call `run_file`: the harness hands over samples and wants samples back, with no file I/O
and no encoder in the loop. The stages are the same functions `run_file` calls, in the same order,
so a number here is a number about the shipped engine.

The preset is part of the pipeline identity (`product-balanced`, version = `PRESET_VERSION`), so
the three levels get separate run directories and a report can never mix them up. It is stored as
its *name*, not the `Preset` object, because the harness writes `vars(pipeline)` into a JSON run
config and a dataclass in there would make every run unrecordable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import chain

import numpy as np

from voiceiso.audio.chunker import DEFAULT_CHUNK_MS as FILE_CHUNK_MS
from voiceiso.audio.chunker import DEFAULT_OVERLAP_MS, StreamChunker, Stitcher
from voiceiso.loudness import match_loudness
from voiceiso.models.base import DEFAULT_CHUNK_MS, Separator
from voiceiso.models.registry import ModelUnavailable, UnknownModel, load
from voiceiso.pipeline import separate_and_blend
from voiceiso.postprocess import postprocess
from voiceiso.presets import PRESET_VERSION, Preset, get_preset


@dataclass
class ProductPipeline:
    """One preset of the T4 chain, chunked exactly as `voiceiso run` chunks it."""

    separator: Separator
    preset: str = "balanced"
    chunk_ms: float = DEFAULT_CHUNK_MS
    file_chunk_ms: float = FILE_CHUNK_MS
    overlap_ms: float = DEFAULT_OVERLAP_MS
    #: The shipped chain matches the file's loudness to the input. Off is only useful to a
    #: measurement that has to see the separator's own attenuation (see the 4.10 plan).
    loudness_match: bool = True
    name: str = field(init=False)
    version: str = field(init=False)
    spec: dict[str, object] = field(init=False)

    def __post_init__(self) -> None:
        level = get_preset(self.preset)  # an unknown name fails here, listing the levels
        separator = self.separator
        self.name = f"product-{level.name}"
        self.version = str(PRESET_VERSION)
        self.spec = {
            "separator": separator.spec.id,
            "chunk_ms": self.chunk_ms,
            "file_chunk_ms": self.file_chunk_ms,
            "overlap_ms": self.overlap_ms,
            "loudness_match": self.loudness_match,
            "preset": level.name,
            "preset_version": PRESET_VERSION,
            "blend": level.blend,
            "gate_threshold_db": level.gate_threshold,
            "min_gain_db": level.min_gain,
            "post_filter": level.post_filter,
        }
        # `vars(pipeline)` is written into the run config; keep the model object out of it.
        object.__setattr__(self, "_separator", separator)
        del self.__dict__["separator"]

    @property
    def level(self) -> Preset:
        """The preset table row this pipeline runs."""
        return get_preset(self.preset)

    def run(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(f"product pipeline takes mono audio, got shape {audio.shape}")
        level = self.level
        chunker = StreamChunker(sample_rate, self.file_chunk_ms, self.overlap_ms)
        stitcher = Stitcher(audio.size)
        for span, block in chain(chunker.feed(audio), chunker.finish()):
            separated = separate_and_blend(
                self._separator,
                block,
                sample_rate,
                preset=level,
                chunk_ms=self.chunk_ms,
            )
            stitcher.add(span, postprocess(separated, sample_rate, level))
        cleaned = stitcher.finish(pad=True)
        if not self.loudness_match:
            return cleaned
        return np.asarray(match_loudness(audio, cleaned, sample_rate), dtype=np.float32)


def build_product_pipeline(
    preset: str = "balanced",
    *,
    model: str = "htdemucs",
    chunk_ms: float = DEFAULT_CHUNK_MS,
) -> ProductPipeline:
    """Build one preset from the registry, naming the exact reason when it cannot be built."""
    try:
        separator = load(model)
    except (UnknownModel, ModelUnavailable) as exc:
        # The harness reports FetchError cleanly; a load failure must not look like a crash.
        from .fetch import FetchError

        raise FetchError(str(exc)) from None
    return ProductPipeline(separator=separator, preset=preset, chunk_ms=chunk_ms)
