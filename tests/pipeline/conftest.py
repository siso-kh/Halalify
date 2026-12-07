"""Deterministic separators for pipeline tests: no weights, no torch, no waiting.

Each fake implements the real `Separator` contract exactly (mono in, same length out, `reset()`
between streams), so a test of the *pipeline* never depends on a model being downloadable. The
three behaviours are chosen because they make the blend arithmetic checkable by hand:

* `identity` — the separator changes nothing; the output must be bit-identical to the input at
  every preset;
* `silence` — the worst case, it deletes everything; the output must be the input attenuated by
  exactly `1 - blend`;
* `attenuate` — it removes a known number of dB; the output gain must follow the blend linearly.
"""

from __future__ import annotations

import numpy as np
import pytest

from voiceiso.models.base import SeparatorSpec


class FakeSeparator:
    """A separator with a stated behaviour and an audit trail of every call."""

    def __init__(self, mode: str = "identity", *, gain_db: float = -6.0) -> None:
        if mode not in {"identity", "silence", "attenuate"}:
            raise ValueError(f"unknown fake mode {mode!r}")
        self.mode = mode
        self.linear_gain = np.float32(10.0 ** (gain_db / 20.0))
        self.spec = SeparatorSpec(
            name=f"fake-{mode}",
            version="1",
            sample_rate=None,
            note=f"deterministic test separator ({mode})",
        )
        self.calls = 0
        self.resets = 0
        self.chunk_sizes: list[int] = []

    def reset(self) -> None:
        self.resets += 1

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        self.calls += 1
        self.chunk_sizes.append(int(chunk.size))
        if self.mode == "identity":
            return chunk.copy()
        if self.mode == "silence":
            return np.zeros_like(chunk)
        return (chunk * self.linear_gain).astype(np.float32)


@pytest.fixture
def fake_identity() -> FakeSeparator:
    return FakeSeparator("identity")


@pytest.fixture
def fake_silence() -> FakeSeparator:
    return FakeSeparator("silence")


@pytest.fixture
def fake_attenuate() -> FakeSeparator:
    return FakeSeparator("attenuate", gain_db=-6.0)
