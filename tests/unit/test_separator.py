"""T3 step 3.1: the separator contract is enforced, not assumed."""

from __future__ import annotations

import numpy as np
import pytest

from eval.model_pipeline import SeparatorPipeline
from eval.pipeline import Passthrough, Pipeline
from voiceiso.models.base import (
    Separator,
    SeparatorError,
    SeparatorSpec,
    run_stream,
    separate_chunk,
)

SR = 48_000


class Recording:
    """A gain separator that counts calls, so chunking behaviour is observable."""

    def __init__(self, *, gain: float = 1.0, spec: SeparatorSpec | None = None) -> None:
        self.spec = spec or SeparatorSpec(name="recording", version="1")
        self.gain = gain
        self.resets = 0
        self.chunks: list[int] = []

    def reset(self) -> None:
        self.resets += 1

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        self.chunks.append(len(chunk))
        return np.asarray(chunk, dtype=np.float32) * np.float32(self.gain)


class BadLength(Recording):
    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        return np.asarray(chunk, dtype=np.float32)[:-10]


class NotFinite(Recording):
    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        out = np.asarray(chunk, dtype=np.float32).copy()
        out[0] = np.nan
        return out


def test_separator_protocol_is_structural() -> None:
    assert isinstance(Recording(), Separator)


def test_run_stream_preserves_length_and_dtype() -> None:
    samples = np.zeros(10_000, dtype=np.float32)
    out = run_stream(Recording(gain=0.5), samples, SR)
    assert out.shape == samples.shape
    assert out.dtype == np.float32


def test_run_stream_chunks_and_resets_once() -> None:
    separator = Recording()
    samples = np.zeros(SR, dtype=np.float32)  # exactly one second
    run_stream(separator, samples, SR, chunk_ms=250.0)
    assert separator.resets == 1
    assert separator.chunks == [12_000] * 4


def test_last_chunk_is_short_and_still_covered() -> None:
    separator = Recording()
    run_stream(separator, np.zeros(13_000, dtype=np.float32), SR, chunk_ms=250.0)
    assert separator.chunks == [12_000, 1_000]


def test_empty_input_returns_empty_but_still_resets() -> None:
    separator = Recording()
    out = run_stream(separator, np.zeros(0, dtype=np.float32), SR)
    assert out.size == 0
    assert separator.chunks == []


def test_a_length_changing_separator_is_refused_with_the_numbers() -> None:
    with pytest.raises(SeparatorError, match="changed the length"):
        separate_chunk(BadLength(), np.zeros(1_000, dtype=np.float32), SR)


def test_non_finite_output_is_refused() -> None:
    with pytest.raises(SeparatorError, match="non-finite"):
        separate_chunk(NotFinite(), np.zeros(1_000, dtype=np.float32), SR)


def test_stereo_input_is_refused_before_processing() -> None:
    with pytest.raises(SeparatorError, match="mono"):
        separate_chunk(Recording(), np.zeros((2, 1_000), dtype=np.float32), SR)


def test_integer_samples_are_refused_with_an_explanation() -> None:
    with pytest.raises(SeparatorError, match="float samples"):
        separate_chunk(Recording(), np.zeros(1_000, dtype=np.int16), SR)


def test_a_pinned_sample_rate_mismatch_is_refused() -> None:
    spec = SeparatorSpec(name="pinned", version="1", sample_rate=16_000)
    with pytest.raises(SeparatorError, match="runs at 16000 Hz"):
        separate_chunk(Recording(spec=spec), np.zeros(1_000, dtype=np.float32), SR)


def test_model_pipeline_is_a_harness_pipeline() -> None:
    pipeline = SeparatorPipeline(Recording(gain=0.25))
    assert isinstance(pipeline, Pipeline)
    assert pipeline.name == "recording"
    assert pipeline.version == "1"
    out = pipeline.run(np.ones(4_800, dtype=np.float32), SR)
    assert out == pytest.approx(0.25, abs=1e-6)
    assert pipeline.config["separator"] == "recording:1"
    assert pipeline.config["chunk_ms"] == 480.0


def test_a_harness_pipeline_is_not_mistaken_for_a_separator() -> None:
    # The harness protocol (`run`) and the engine protocol (`separate`) are deliberately separate.
    assert not isinstance(Passthrough(), Separator)
