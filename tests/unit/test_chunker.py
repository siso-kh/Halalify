"""Chunking a stream and stitching it back: coverage, exactness, and the cross-fade (F2)."""

from __future__ import annotations

import numpy as np
import pytest

from voiceiso.audio.chunker import (
    ChunkError,
    ChunkGrid,
    Stitcher,
    fade_weights,
    stitch,
)
from voiceiso.models.base import PRODUCT_SAMPLE_RATE

SR = PRODUCT_SAMPLE_RATE
CHUNK_MS = 10_000.0
OVERLAP_MS = 1_000.0


def grid(total: int, *, chunk_ms: float = CHUNK_MS, overlap_ms: float = OVERLAP_MS) -> ChunkGrid:
    return ChunkGrid(total=total, sample_rate=SR, chunk_ms=chunk_ms, overlap_ms=overlap_ms)


def noise(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (0.2 * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def ramp_identity(samples: np.ndarray, g: ChunkGrid) -> np.ndarray:
    """Chunk, hand every block back unchanged, stitch — the passthrough case."""
    return stitch(g, ((span, block) for span, block in g.blocks(samples)))


def test_spans_cover_the_stream_in_order() -> None:
    g = grid(35 * SR)
    spans = g.spans()
    assert spans[0][0] == 0
    assert spans[-1][1] == g.total
    assert [start for start, _ in spans] == [i * g.hop for i in range(len(spans))]
    for (_, stop), (start, _) in zip(spans, spans[1:]):
        assert start < stop, "chunks must overlap, not merely touch"
        assert stop - start == g.overlap, "every interior overlap is exactly the configured one"


def test_spans_respect_the_frame_size_and_finish_exactly() -> None:
    g = grid(35 * SR + 123)
    spans = g.spans()
    assert len(spans) == 4  # 0-10 s, 9-19 s, 18-28 s, 27-28 s+123 samples
    for start, stop in spans[:-1]:
        assert stop - start == g.frame
    assert spans[-1][1] == g.total
    assert all(stop <= g.total for _, stop in spans)


@pytest.mark.parametrize("total", [0, 1, 7, 480, SR - 1])
def test_short_inputs_are_one_chunk(total: int) -> None:
    spans = grid(total).spans()
    if total == 0:
        assert spans == ()
    else:
        assert spans == ((0, total),)


def test_grid_rejects_an_overlap_that_swallows_the_chunk() -> None:
    with pytest.raises(ChunkError, match="longer than the overlap"):
        grid(SR, chunk_ms=1_000.0, overlap_ms=1_000.0)
    with pytest.raises(ChunkError, match="overlap must be positive"):
        grid(SR, overlap_ms=0.0)


def test_frame_overlap_and_hop_are_sample_exact() -> None:
    g = grid(1)
    assert (g.frame, g.overlap, g.hop) == (480_000, 48_000, 432_000)


@pytest.mark.parametrize(
    "seconds,extra",
    [
        (35.0, 0),        # a whole number of frames
        (35.0, 7),        # odd tail, shorter than a frame
        (28.0, 1),        # exactly two frames plus one sample
        (10.0, 3),        # one frame plus a tail: the shortest overlap case
        (0.5, 0),         # shorter than one chunk
    ],
)
def test_passthrough_reconstructs_the_input_exactly(seconds: float, extra: int) -> None:
    """The identity F2 rests on: chunking without a separator changes nothing, bit for bit."""
    samples = noise(seconds)[: int(seconds * SR) + extra]
    g = grid(samples.size)
    result = ramp_identity(samples, g)
    assert result.size == samples.size
    assert np.array_equal(result, samples)


def test_a_long_passthrough_is_exact() -> None:
    """Two minutes, so the identity is checked across many overlaps, not just one."""
    samples = noise(120.0, seed=7)
    g = grid(samples.size)
    result = ramp_identity(samples, g)
    assert len(g.spans()) == 14  # 13 full frames plus a shortened tail
    assert result.size == 120 * SR
    assert np.array_equal(result, samples)


def test_cross_fade_sums_to_unity_on_constant_audio() -> None:
    """Two identical constant chunks must sum to exactly that constant, sample for sample."""
    samples = np.ones(35 * SR, dtype=np.float32)
    result = ramp_identity(samples, grid(samples.size))
    assert np.all(result == 1.0)


def test_cross_fade_is_a_smooth_ramp_without_a_step() -> None:
    """A 0 -> 1 transition must arrive through the overlap, monotonically, never as a jump."""
    g = grid(20 * SR)
    first, second = g.spans()[0], g.spans()[1]
    stitcher = Stitcher(g.total)
    stitcher.add(first, np.zeros(first[1] - first[0], dtype=np.float32))
    stitcher.add(second, np.ones(second[1] - second[0], dtype=np.float32))
    # A zero-length chunk is not produced by spans(), so fill the rest with ones to finish.
    for span in g.spans()[2:]:
        stitcher.add(span, np.ones(span[1] - span[0], dtype=np.float32))
    result = stitcher.finish()

    overlap = result[second[0] : first[1]]
    assert overlap.size == g.overlap
    assert np.all(overlap > 0.0) and np.all(overlap < 1.0)
    assert np.all(np.diff(overlap) > 0.0), "the fade must rise monotonically"
    assert np.array_equal(result[first[1] :], np.ones(result.size - first[1], dtype=np.float32))
    # The largest single-sample step anywhere is one fade increment, not a discontinuity.
    assert np.max(np.abs(np.diff(np.concatenate([np.zeros(1), result])))) < 0.01


def test_fade_weights_are_bounded_and_symmetric() -> None:
    weights = fade_weights(48_000)
    assert weights.dtype == np.float32
    assert np.all((weights > 0.0) & (weights < 1.0))
    assert weights[0] == pytest.approx(float(0.5 / 48_000), abs=1e-9)
    # Complement of the reverse ramp: the pair sums to unity everywhere.
    assert np.max(np.abs(weights + weights[::-1] - 1.0)) < 1e-6


def test_fade_weights_of_nothing_is_empty() -> None:
    assert fade_weights(0).size == 0


def test_stitcher_refuses_a_gap() -> None:
    g = grid(30 * SR)
    stitcher = Stitcher(g.total)
    first, second = g.spans()[0], g.spans()[1]
    stitcher.add(first, np.zeros(first[1] - first[0], dtype=np.float32))
    later = (second[0] + g.hop, second[1] + g.hop)
    with pytest.raises(ChunkError, match="gap"):
        stitcher.add(later, np.zeros(later[1] - later[0], dtype=np.float32))


def test_stitcher_refuses_a_wrong_sized_block() -> None:
    g = grid(SR)
    stitcher = Stitcher(g.total)
    with pytest.raises(ChunkError, match="samples"):
        stitcher.add((0, g.total), np.zeros(g.total - 1, dtype=np.float32))


def test_stitcher_refuses_to_finish_a_partial_stream() -> None:
    g = grid(30 * SR)
    stitcher = Stitcher(g.total)
    first = g.spans()[0]
    stitcher.add(first, np.zeros(first[1] - first[0], dtype=np.float32))
    with pytest.raises(ChunkError, match="incomplete"):
        stitcher.finish()


def test_stitcher_can_pad_a_codec_shortfall_but_not_a_gap() -> None:
    stitcher = Stitcher(100)
    stitcher.add((0, 60), np.ones(60, dtype=np.float32))
    with pytest.raises(ChunkError, match="incomplete"):
        stitcher.finish()
    padded = stitcher.finish(pad=True)
    assert padded.size == 100
    assert np.all(padded[:60] == 1.0)
    assert np.all(padded[60:] == 0.0), "the shortfall stays silence, it is never invented"


def test_grid_blocks_pairs_spans_with_the_right_audio() -> None:
    samples = np.arange(25 * SR, dtype=np.float32)
    g = grid(samples.size)
    seen = list(g.blocks(samples))
    assert len(seen) == len(g.spans())
    for (start, stop), block in seen:
        assert np.array_equal(block, samples[start:stop])
