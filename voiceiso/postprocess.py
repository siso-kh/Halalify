"""Post-processing: the residual-music gate, the gain floor, and the optional high-pass (4.4).

A separator is never perfect. What it leaves behind is *residual music*: the hi-hat under a
consonant, the pad that was quieter than the voice, the tail of a chord after the sentence ended.
Deleting it wholesale is what produces the "underwater" sound people describe, and deleting it
with a hard switch is worse — a click at every boundary, which is the one artefact a listener
notices before anything else.

So the gate here is a **downward expander with a floor and a speed limit**:

* every 5 ms it asks one question about the last 20 ms — is this passage loud enough to be
  speech (`gate_threshold`, dBFS)? — and wants either no change or `min_gain`;
* it *moves* toward that answer with an attack/release time constant, then a hard rate cap, so
  the gain curve can never jump. `MAX_GAIN_SLOPE_DB_PER_MS` is the guarantee, and
  `tests/unit/test_postprocess.py` measures the gate against it;
* `min_gain` is a floor, not a mute: a Strict clip may duck 24 dB, never to silence, because a
  hole in speech is worse than a little music;
* silence in is silence out, exactly. Nothing here adds a noise floor, dithers, or "fills" a
  quiet passage — the output of an all-zero buffer is bit-identical zeros (F7's silent-input
  case, and the reason the tests assert `array_equal`, not a tolerance).

The high-pass is a zero-phase 2nd-order Butterworth applied in the frequency domain. scipy is not
a dependency of the engine (numpy only, and the app ships neither), and a zero-phase magnitude
response avoids the phase smear a causal biquad would add at every chunk boundary. The engine's
job is to write a file, so an offline filter is the right tool; the mobile app will use its own
DSP stage in T5/T6.

Order follows the pipeline contract: gate first, then the high-pass. The threshold is calibrated
against the *input* level, so the gate has to see the signal as it arrived, not a version already
filtered under it.
"""

from __future__ import annotations

import numpy as np

from .presets import Preset

#: Envelope analysis: a 20 ms window every 5 ms. Short enough to catch a syllable gap, long
#: enough that the level does not chase individual periods of a 100 Hz voice.
GATE_FRAME_MS = 20.0
GATE_HOP_MS = 5.0

#: The speed limit. 0.2 dB/ms caps any 5 ms window at 1 dB, well under the 3 dB the task allows,
#: so the guarantee survives a rounding change in the smoothing below.
MAX_GAIN_SLOPE_DB_PER_MS = 0.2

#: Closing is faster than opening: duck a music-only passage promptly, but come back slowly
#: enough that a consonant does not open the gate and click.
CLOSE_MS = 8.0
OPEN_MS = 40.0

#: Levels below this are treated as digital silence and kept at the floor rather than chased.
FLOOR_DBFS = -120.0

#: The gate never attenuates more than this in one go (a hard bound on the whole stage).
MAX_ATTENUATION_DB = 60.0


class PostProcessError(Exception):
    """The stage was handed audio or parameters it cannot process."""


def _frame_bounds(size: int, frame: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Start/stop sample indices of every analysis frame, always inside the buffer."""
    if size <= frame:
        return np.zeros(1, dtype=np.int64), np.array([size], dtype=np.int64)
    starts = np.arange(0, size - frame + 1, hop, dtype=np.int64)
    if starts[-1] + frame < size:
        # Cover the tail so the last samples are gated too.
        starts = np.append(starts, size - frame)
    return starts, starts + frame


def frame_levels_db(audio: np.ndarray, sample_rate: int, *, frame_ms: float, hop_ms: float):
    """Short-time RMS in dBFS, plus the sample index of each frame's centre.

    Computed from a cumulative sum of squares, so the cost is one pass over the buffer no matter
    how many frames there are — the mobile app will not have a fast Python loop to spare.
    """
    samples = np.asarray(audio, dtype=np.float64)
    frame = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    if samples.size == 0:
        return np.zeros(0), np.zeros(0, dtype=np.int64)

    squares = np.concatenate(([0.0], np.cumsum(samples * samples)))
    starts, stops = _frame_bounds(samples.size, frame, hop)
    counts = np.maximum(stops - starts, 1)
    mean_power = (squares[stops] - squares[starts]) / counts
    levels = 10.0 * np.log10(np.maximum(mean_power, 10.0 ** (FLOOR_DBFS / 10.0)))
    centres = (starts + stops) // 2
    return levels, centres


def gain_curve_db(
    audio: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float,
    floor_db: float,
    frame_ms: float = GATE_FRAME_MS,
    hop_ms: float = GATE_HOP_MS,
    max_slope_db_per_ms: float = MAX_GAIN_SLOPE_DB_PER_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """The gate's gain (dB) at each analysis frame centre, and those centres.

    Exposed because "smooth" has to be measurable: the tests read this curve directly and check
    that no 5 ms window moves it more than the stated limit.
    """
    if floor_db > 0.0:
        raise PostProcessError(f"floor_db is an attenuation (<= 0), got {floor_db}")
    if max_slope_db_per_ms <= 0.0:
        raise PostProcessError(
            f"max_slope_db_per_ms must be positive, got {max_slope_db_per_ms}"
        )

    levels, centres = frame_levels_db(audio, sample_rate, frame_ms=frame_ms, hop_ms=hop_ms)
    if levels.size == 0:
        return np.zeros(0), centres

    target = np.where(levels >= threshold_db, 0.0, max(floor_db, -MAX_ATTENUATION_DB))
    gains = np.empty_like(target)

    hop_s = hop_ms / 1000.0
    close_alpha = 1.0 - np.exp(-hop_ms / CLOSE_MS)
    open_alpha = 1.0 - np.exp(-hop_ms / OPEN_MS)
    max_step = max_slope_db_per_ms * hop_ms

    # Start where the first frame wants to be: a file must not open with a fade from nowhere.
    current = float(target[0])
    gains[0] = current
    for index in range(1, target.size):
        wanted = float(target[index])
        alpha = close_alpha if wanted < current else open_alpha
        moved = current + alpha * (wanted - current)
        step = np.clip(moved - current, -max_step, max_step)
        current += step
        gains[index] = current
    return gains, centres


def apply_gate(
    audio: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float,
    floor_db: float,
    frame_ms: float = GATE_FRAME_MS,
    hop_ms: float = GATE_HOP_MS,
    max_slope_db_per_ms: float = MAX_GAIN_SLOPE_DB_PER_MS,
) -> np.ndarray:
    """Duck everything below `threshold_db` toward `floor_db`, smoothly. Length never changes."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise PostProcessError(f"the gate takes mono audio, got shape {samples.shape}")
    if floor_db > 0.0:
        raise PostProcessError(f"floor_db is an attenuation (<= 0), got {floor_db}")
    if max_slope_db_per_ms <= 0.0:
        raise PostProcessError(
            f"max_slope_db_per_ms must be positive, got {max_slope_db_per_ms}"
        )
    if samples.size == 0:
        return samples.copy()
    if not np.any(samples):
        # Silence is already what the gate would produce; returning it untouched keeps it
        # bit-exact instead of multiplying an exact zero by a curve.
        return samples.copy()

    gains_db, centres = gain_curve_db(
        samples,
        sample_rate,
        threshold_db=threshold_db,
        floor_db=floor_db,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        max_slope_db_per_ms=max_slope_db_per_ms,
    )
    if gains_db.size == 0:
        return samples.copy()

    # Linear interpolation of the gain curve onto every sample: the curve is piecewise linear,
    # so no sample can move further than its neighbouring frame centres did.
    positions = np.arange(samples.size, dtype=np.float64)
    if centres.size == 1:
        curve_db = np.full(samples.size, gains_db[0], dtype=np.float64)
    else:
        curve_db = np.interp(positions, centres.astype(np.float64), gains_db)
    curve = np.power(10.0, curve_db / 20.0).astype(np.float32)
    return (samples * curve).astype(np.float32)


def highpass(audio: np.ndarray, sample_rate: int, cutoff_hz: float) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth high-pass. `cutoff_hz <= 0` returns the input."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise PostProcessError(f"the high-pass takes mono audio, got shape {samples.shape}")
    if cutoff_hz <= 0.0 or samples.size == 0:
        return samples.copy()
    if not np.any(samples):
        return samples.copy()

    spectrum = np.fft.rfft(samples.astype(np.float64))
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate)
    with np.errstate(divide="ignore"):
        ratio = np.where(freqs > 0.0, cutoff_hz / np.maximum(freqs, 1e-12), np.inf)
    # Butterworth, order 2: |H(f)|^2 = 1 / (1 + (fc/f)^4). |H(0)| = 0, |H(fc)| = -3 dB.
    magnitude = 1.0 / np.sqrt(1.0 + ratio**4)
    return np.fft.irfft(spectrum * magnitude, n=samples.size).astype(np.float32)


def postprocess(audio: np.ndarray, sample_rate: int, preset: Preset | str) -> np.ndarray:
    """The whole post-processing chain for one level: gate, then the preset's high-pass."""
    from .presets import get_preset

    level = get_preset(preset) if isinstance(preset, str) else preset
    gated = apply_gate(
        audio,
        sample_rate,
        threshold_db=level.gate_threshold,
        floor_db=level.min_gain,
    )
    return highpass(gated, sample_rate, level.highpass_hz)
