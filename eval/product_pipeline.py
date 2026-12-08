"""Harness adapter: the *product* chain at one sensitivity level, behind `Pipeline`.

The harness already scores `run(samples, sr) -> samples` (T2). This adapter makes that call mean
"what `voiceiso run` would produce": 10 s file chunks with 1 s overlap, the separator at its own
480 ms chunk, blend per preset, post-process, stitch, then whole-file loudness matching.

Why not call `run_file`: the harness hands over samples and wants samples back, with no file I/O
and no encoder in the loop. But the stages are not re-implemented here — `run` builds the same
`voiceiso.chain.SampleChain` the CLI runs and pushes the whole file through it, so a number here
is a number about the shipped engine by construction, not by careful duplication.

The preset is part of the pipeline identity (`product-balanced`, version = `PRESET_VERSION`), so
the three levels get separate run directories and a report can never mix them up. It is stored as
its *name*, not the `Preset` object, because the harness writes `vars(pipeline)` into a JSON run
config and a dataclass in there would make every run unrecordable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from voiceiso.audio.chunker import DEFAULT_CHUNK_MS as FILE_CHUNK_MS
from voiceiso.audio.chunker import DEFAULT_OVERLAP_MS
from voiceiso.chain import SampleChain
from voiceiso.loudness import MAX_MATCH_BOOST_DB
from voiceiso.models.base import DEFAULT_CHUNK_MS, Separator
from voiceiso.models.registry import ModelUnavailable, UnknownModel, load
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
    #: Ceiling on the upward part of that match (D-029); it is part of the pipeline's identity.
    max_boost_db: float = MAX_MATCH_BOOST_DB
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
            "max_boost_db": self.max_boost_db,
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
        """The same `SampleChain` `voiceiso run` builds, fed the whole file at once."""
        audio = np.asarray(samples, dtype=np.float32)
        if audio.ndim != 1:
            raise ValueError(f"product pipeline takes mono audio, got shape {audio.shape}")
        chain = SampleChain(
            self._separator,
            self.preset,
            total=audio.size,
            sample_rate=sample_rate,
            chunk_ms=self.chunk_ms,
            file_chunk_ms=self.file_chunk_ms,
            overlap_ms=self.overlap_ms,
            max_boost_db=self.max_boost_db,
        )
        chain.push(audio)
        return chain.finish(audio, loudness_match=self.loudness_match)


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
