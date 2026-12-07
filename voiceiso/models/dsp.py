"""C0 — the DSP baseline: spectral gating of the stationary part of the mix (T3 step 3.2).

Every model comparison needs a floor that is always available, always licence-clean and fast
enough to ship if no neural model wins. This is that floor: no weights, numpy only.

**What it removes.** Music beds are, in large part, *stationary*: a chord pad, a drone, a bowed
string, a held note occupy the same bins at roughly the same level for seconds. Speech is
transient — it starts, stops, and its harmonics move. So the estimator is a per-bin minimum over a
3-second history (classic minimum statistics), and the gain is a soft subtraction of that floor
from the current frame, floored at `floor_db` so the mask can never open a total hole in the
speech:

    gain(f, t) = max(10 ** (floor_db / 20), 1 - over_subtraction * floor(f) / power(f, t))

**What it cannot remove**, and the report will say so: percussion, plucked instruments and anything
that is itself transient look exactly like speech to this estimator. The baseline is expected to be
poor on `spoken-instruments` and on the `percussion-bass` beds, and that is the measurement the
neural candidates have to beat.

**Why it is stateful.** The floor has to be estimated over seconds, not over one 480 ms chunk: a
chunk that happens to be all speech would otherwise raise its own floor and the gate would cut the
speech it was meant to keep. The history lives in the separator and is cleared by `reset()`, so one
file never inherits the previous file's music.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .base import SeparatorSpec


@dataclass(frozen=True)
class DspConfig:
    """The tunables, all recorded in the run config so a number can be reproduced."""

    window: int = 1024
    hop: int = 256
    history_s: float = 3.0
    percentile: float = 10.0
    over_subtraction: float = 2.0
    floor_db: float = -20.0
    epsilon: float = 1e-12


class DspBaseline:
    """Spectral-gate separator: removes the stationary part of the mix, keeps the transients."""

    def __init__(
        self,
        *,
        window: int = 1024,
        hop: int = 256,
        history_s: float = 3.0,
        percentile: float = 10.0,
        over_subtraction: float = 2.0,
        floor_db: float = -20.0,
    ) -> None:
        if window <= 0 or hop <= 0 or hop > window:
            raise ValueError("window and hop must be positive, with hop <= window")
        if not 0.0 < percentile <= 100.0:
            raise ValueError("percentile must be in (0, 100]")
        if floor_db > 0.0:
            raise ValueError("floor_db must be <= 0 dB: the gate attenuates, it does not boost")
        self.config = DspConfig(
            window=int(window),
            hop=int(hop),
            history_s=float(history_s),
            percentile=float(percentile),
            over_subtraction=float(over_subtraction),
            floor_db=float(floor_db),
        )
        self.spec = SeparatorSpec(
            name="dsp-baseline",
            version="1",
            sample_rate=None,
            latency_ms=0.0,
            note="spectral gate over minimum statistics; removes stationary beds only",
            extra={
                "window": str(self.config.window),
                "hop": str(self.config.hop),
                "history_s": f"{self.config.history_s:g}",
                "percentile": f"{self.config.percentile:g}",
                "over_subtraction": f"{self.config.over_subtraction:g}",
                "floor_db": f"{self.config.floor_db:g}",
            },
        )
        self._floor_gain = float(10.0 ** (self.config.floor_db / 20.0))
        self._window = np.hanning(self.config.window + 1)[:-1].astype(np.float32)
        self._history: deque[np.ndarray] = deque()

    # -- state ---------------------------------------------------------------

    def reset(self) -> None:
        """Forget the history: the next stream starts its floor estimate from scratch."""
        self._history.clear()

    def _history_limit(self, sample_rate: int) -> int:
        frames = int(round(self.config.history_s * sample_rate / self.config.hop))
        return max(1, frames)

    # -- processing ----------------------------------------------------------

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = np.asarray(chunk, dtype=np.float32)
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)

        window, hop = self.config.window, self.config.hop
        # A chunk has to be *fully overlapped* before it is divided by the window sum: with only
        # one analysis window, the first samples of a frame sit under a near-zero window value and
        # dividing by it amplifies them. Pre-padding by window - hop gives every sample of the
        # real audio the same number of overlapping frames, so the normalisation is flat.
        pad = window - hop
        covered = pad + audio.size + pad
        padded_length = window + max(0, (covered - window + hop - 1) // hop) * hop
        padded = np.zeros(padded_length, dtype=np.float32)
        padded[pad : pad + audio.size] = audio
        frames = 1 + (padded_length - window) // hop

        spectra = np.empty((frames, window // 2 + 1), dtype=np.complex64)
        for index in range(frames):
            start = index * hop
            spectra[index] = np.fft.rfft(padded[start : start + window] * self._window)

        power = (np.abs(spectra) ** 2).astype(np.float32)
        limit = self._history_limit(sample_rate)
        for row in power:
            self._history.append(row)
        while len(self._history) > limit:
            self._history.popleft()
        estimate = np.percentile(np.stack(tuple(self._history)), self.config.percentile, axis=0)

        ratio = self.config.over_subtraction * estimate / np.maximum(power, self.config.epsilon)
        gain = np.maximum(self._floor_gain, 1.0 - ratio).astype(np.float32)

        output = np.zeros(padded_length, dtype=np.float32)
        normalisation = np.zeros(padded_length, dtype=np.float32)
        window_squared = self._window**2
        for index in range(frames):
            start = index * hop
            frame = np.fft.irfft(spectra[index] * gain[index], n=window).astype(np.float32)
            output[start : start + window] += frame * self._window
            normalisation[start : start + window] += window_squared

        # Overlap-add divides by the summed analysis window squared, so a flat signal stays flat
        # (a synthesis window would do it too, at the cost of a second window multiply).
        window_sum = normalisation[pad : pad + audio.size]
        safe = np.where(window_sum > 1e-8, window_sum, 1.0)
        result = output[pad : pad + audio.size] / safe
        return np.ascontiguousarray(result, dtype=np.float32)
