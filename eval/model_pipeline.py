"""Harness adapter: a `Separator` presented as the `Pipeline` the harness already scores.

The harness must stay model-agnostic — it scores `run(samples, sr) -> samples` and knows nothing
about chunking, weights or devices. The engine is chunk-to-chunk (T3 step 3.1), so the two are
joined here, in `eval/`, once:

* `SeparatorPipeline` chunks the clip exactly as the app will (`run_stream`), so the harness
  measures the product's chunk size rather than an idealised whole-file pass;
* the run config records the separator's spec and the chunk size, so a result can be traced back
  to the engine that produced it.

Nothing here imports a model family; `eval/` gets a separator from `voiceiso.models.registry` by
name, which keeps torch and ONNX out of the harness until a candidate that needs them is built.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from voiceiso.models.base import DEFAULT_CHUNK_MS, Separator, run_stream
from voiceiso.models.registry import load


@dataclass
class SeparatorPipeline:
    """A separator, chunked the way the app chunks it, behind `Pipeline.run`.

    `spec` is a plain dict on purpose: the harness records `vars(pipeline)` in the run config, so
    everything a reader needs (which separator, which chunk, which weights) has to be JSON-safe,
    and the separator object itself is kept under a leading underscore so it is not picked up.
    """

    separator: Separator
    chunk_ms: float = DEFAULT_CHUNK_MS
    name: str = field(init=False)
    version: str = field(init=False)
    spec: dict[str, object] = field(init=False)

    def __post_init__(self) -> None:
        separator = self.separator
        self.name = separator.spec.name
        self.version = separator.spec.version
        self.spec = {"id": separator.spec.id, **separator.spec.extra}
        # Keep the object out of `vars()`: a report config must serialise to JSON.
        object.__setattr__(self, "_separator", separator)
        del self.__dict__["separator"]

    @property
    def separator_object(self) -> Separator:
        return self._separator

    @property
    def config(self) -> dict[str, object]:
        return {"separator": self._separator.spec.id, "chunk_ms": self.chunk_ms, **self.spec}

    def run(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        return run_stream(self._separator, samples, sample_rate, chunk_ms=self.chunk_ms)


def build_pipeline(name: str, *, chunk_ms: float = DEFAULT_CHUNK_MS) -> SeparatorPipeline:
    """Load a registered candidate by name and wrap it for the harness."""
    return SeparatorPipeline(load(name), chunk_ms=chunk_ms)
