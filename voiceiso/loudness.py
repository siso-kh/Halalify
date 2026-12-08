"""Integrated loudness (ITU-R BS.1770-4) and the match that keeps it constant.

Why this belongs in a voice-isolation pipeline at all: a separator that removes 20 dB of music
also removes energy, so a "cleaned" clip that is 8 dB quieter than its input sounds worse than the
original even when the isolation is perfect. The product promise is that you hear the voice, at
the level you recorded it — so the output is measured and trimmed back to the input's loudness,
rather than trusting whatever the model did to the level.

**The measurement is the standard, not an approximation of it.** BS.1770 is: K-weight the signal
(two biquads — a high shelf and a high-pass), split into 400 ms blocks with 75 % overlap, gate
blocks below -70 LUFS absolutely and below (mean - 10 LU) relatively, then take
`-0.691 + 10·log10(mean power)` of what survives. The published 48 kHz coefficients are used
verbatim at the product rate; other rates are designed from the standard's analog prototype
(1681.97 Hz / 4 dB / Q 0.707 shelf, 38.14 Hz / Q 0.5 high-pass) with the bilinear transform.

**Filtering** is done in the frequency domain with the biquads' exact digital response, with one
second of zero padding on each side. That is linear convolution for any practical purpose, without
a per-sample Python loop (28.8 M samples for a ten-minute file) and without a scipy dependency the
engine does not otherwise need. The mobile build will use a stateful biquad instead; this is the
reference implementation, where being exactly measurable matters more than being cheap.

**Silence has no loudness.** A silent reference means there is nothing to match to, so the match
returns the audio untouched rather than amplifying its noise floor by an arbitrary amount.
"""

from __future__ import annotations

import numpy as np

#: The product's sample rate, where the standard's own coefficients apply exactly.
PRODUCT_RATE = 48_000

#: BS.1770-4 published coefficients at 48 kHz (b, a) for each K-weighting stage.
K_WEIGHTING_48K: tuple[tuple[tuple[float, ...], tuple[float, ...]], ...] = (
    (
        (1.53512485958697, -2.69169618940638, 1.19839281085285),
        (1.0, -1.69065929318241, 0.73248077421585),
    ),
    (
        (1.0, -2.0, 1.0),
        (1.0, -1.99004745483398, 0.99007225036621),
    ),
)

#: The standard's analog prototype, used to design the filters at other rates.
SHELF_F0_HZ = 1681.974450955533
SHELF_GAIN_DB = 3.999843853973347
SHELF_Q = 0.7071752369554196
HIGHPASS_F0_HZ = 38.13547087602444
HIGHPASS_Q = 0.5003270373238773

#: Block geometry and gates, straight from BS.1770-4.
BLOCK_MS = 400.0
HOP_MS = 100.0
ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0
#: The -0.691 dB offset that makes a full-scale 1 kHz sine read 0 LUFS.
CHANNEL_OFFSET = -0.691

#: How much louder than its input a delivered file may be made (D-029). A correction larger than a
#: few dB does not mean "the voice came out quiet", it means the cleaning removed the content, and
#: amplifying what is left is how an emptied music-only file would come back at full level.
MAX_MATCH_BOOST_DB = 6.0


class LoudnessError(Exception):
    """Loudness was asked for something it cannot measure."""


def _design_high_shelf(sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """RBJ high shelf with the standard's f0, gain and Q."""
    a = 10.0 ** (SHELF_GAIN_DB / 40.0)
    w0 = 2.0 * np.pi * SHELF_F0_HZ / sample_rate
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2.0 * SHELF_Q)
    root = 2.0 * np.sqrt(a) * alpha
    b = np.array(
        [
            a * ((a + 1.0) + (a - 1.0) * cos_w0 + root),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0),
            a * ((a + 1.0) + (a - 1.0) * cos_w0 - root),
        ]
    )
    denom = np.array(
        [
            (a + 1.0) - (a - 1.0) * cos_w0 + root,
            2.0 * ((a - 1.0) - (a + 1.0) * cos_w0),
            (a + 1.0) - (a - 1.0) * cos_w0 - root,
        ]
    )
    return b / denom[0], denom / denom[0]


def _design_high_pass(sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """RBJ second-order high-pass with the standard's f0 and Q."""
    w0 = 2.0 * np.pi * HIGHPASS_F0_HZ / sample_rate
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2.0 * HIGHPASS_Q)
    b = np.array([(1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0])
    a = np.array([1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha])
    return b / a[0], a / a[0]


def k_weighting_coefficients(sample_rate: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """The two K-weighting biquads for a rate. At 48 kHz these are the standard's own numbers."""
    if sample_rate <= 0:
        raise LoudnessError(f"sample_rate must be positive, got {sample_rate}")
    if sample_rate == PRODUCT_RATE:
        return tuple(
            (np.array(b, dtype=np.float64), np.array(a, dtype=np.float64))
            for b, a in K_WEIGHTING_48K
        )
    if sample_rate < 8_000:
        raise LoudnessError(
            f"BS.1770 measurement below 8 kHz is not meaningful, got {sample_rate} Hz"
        )
    return (_design_high_shelf(sample_rate), _design_high_pass(sample_rate))


def _biquad_response(
    b: np.ndarray, a: np.ndarray, freqs: np.ndarray, sample_rate: int
) -> np.ndarray:
    """H(e^{jw}) at each frequency, i.e. the biquad's exact digital response."""
    z = np.exp(-2j * np.pi * freqs / sample_rate)
    return (b[0] + b[1] * z + b[2] * z * z) / (a[0] + a[1] * z + a[2] * z * z)


def k_weight(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply the K-weighting filter, returning float64 samples of the same length."""
    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim != 1:
        raise LoudnessError(f"loudness takes mono audio, got shape {samples.shape}")
    if samples.size == 0:
        return samples.copy()

    pad = sample_rate  # one second each side: the wrap-around never touches the signal
    padded = np.concatenate([np.zeros(pad), samples, np.zeros(pad)])
    freqs = np.fft.rfftfreq(padded.size, d=1.0 / sample_rate)
    response = np.ones(freqs.size, dtype=np.complex128)
    for b, a in k_weighting_coefficients(sample_rate):
        response *= _biquad_response(b, a, freqs, sample_rate)
    weighted = np.fft.irfft(np.fft.rfft(padded) * response, n=padded.size)
    return weighted[pad : pad + samples.size]


def block_powers(weighted: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mean square of every 400 ms block (100 ms hop), in the K-weighted domain."""
    block = max(1, int(round(sample_rate * BLOCK_MS / 1000.0)))
    hop = max(1, int(round(sample_rate * HOP_MS / 1000.0)))
    if weighted.size < block:
        return np.array([float(np.mean(weighted * weighted))]) if weighted.size else np.zeros(0)

    squares = np.concatenate(([0.0], np.cumsum(weighted * weighted)))
    starts = np.arange(0, weighted.size - block + 1, hop)
    return (squares[starts + block] - squares[starts]) / block


def integrated_lufs(audio: np.ndarray, sample_rate: int = PRODUCT_RATE) -> float:
    """Integrated loudness in LUFS, or `-inf` for digital silence (and near-silence)."""
    weighted = k_weight(audio, sample_rate)
    if weighted.size == 0:
        return float("-inf")
    powers = block_powers(weighted, sample_rate)
    if powers.size == 0:
        return float("-inf")

    with np.errstate(divide="ignore"):
        loudness = CHANNEL_OFFSET + 10.0 * np.log10(np.maximum(powers, 1e-30))

    above_absolute = loudness > ABSOLUTE_GATE_LUFS
    if not np.any(above_absolute):
        return float("-inf")
    relative_gate = (
        CHANNEL_OFFSET + 10.0 * np.log10(np.mean(powers[above_absolute])) + RELATIVE_GATE_LU
    )
    keep = above_absolute & (loudness > relative_gate)
    if not np.any(keep):
        return float("-inf")
    return float(CHANNEL_OFFSET + 10.0 * np.log10(np.mean(powers[keep])))


def loudness_gain_db(reference: np.ndarray, audio: np.ndarray, sample_rate: int = PRODUCT_RATE) -> float:
    """How much gain (dB) `audio` needs to reach the loudness of `reference`, or 0 if unmeasurable."""
    target = integrated_lufs(reference, sample_rate)
    current = integrated_lufs(audio, sample_rate)
    if not np.isfinite(target) or not np.isfinite(current):
        return 0.0
    return float(target - current)


def match_gain_db(
    reference: np.ndarray,
    audio: np.ndarray,
    sample_rate: int = PRODUCT_RATE,
    *,
    limit_db: float = 24.0,
    boost_limit_db: float | None = None,
) -> float:
    """The dB a match would apply to `audio`, or 0.0 when either side is unmeasurable.

    `limit_db` bounds the correction in both directions; `boost_limit_db` additionally bounds it
    upwards (never cut), so a delivery can restore a level the separation cost without undoing the
    removal itself (D-029). Silence and near-silence resolve to 0.0, so nothing is amplified by an
    arbitrary amount.
    """
    target = integrated_lufs(np.asarray(reference, dtype=np.float32), sample_rate)
    current = integrated_lufs(np.asarray(audio, dtype=np.float32), sample_rate)
    if not np.isfinite(target) or not np.isfinite(current):
        return 0.0
    delta = float(np.clip(target - current, -abs(limit_db), abs(limit_db)))
    if boost_limit_db is not None:
        delta = min(delta, abs(boost_limit_db))
    return delta


def match_loudness(
    reference: np.ndarray,
    audio: np.ndarray,
    sample_rate: int = PRODUCT_RATE,
    *,
    limit_db: float = 24.0,
    boost_limit_db: float | None = None,
    peak_ceiling: float | None = None,
) -> np.ndarray:
    """Trim `audio` to the loudness of `reference`, preserving its length and shape.

    `limit_db` bounds the correction: beyond it the measurement is more likely to be a silence
    gate disagreeing with the separator than a real level difference, and an unbounded gain would
    turn a quiet recording's noise floor into the loudest thing in the file. `boost_limit_db`
    bounds only the upward correction (D-029): the shipped chain passes `MAX_MATCH_BOOST_DB` so a
    file the separator emptied stays quiet instead of being restored to its input level.

    `peak_ceiling` (e.g. 0.999) trades the loudness target for headroom when the correction would
    push the material into clipping; it is off by default because the §4 loudness target is the
    contract and clipping is a separate decision.
    """
    source = np.asarray(audio, dtype=np.float32)
    if source.ndim != 1:
        raise LoudnessError(f"loudness match takes mono audio, got shape {source.shape}")
    if source.size == 0:
        return source.copy()
    if not np.any(source):
        return source.copy()

    delta = match_gain_db(
        reference, source, sample_rate, limit_db=limit_db, boost_limit_db=boost_limit_db
    )
    if delta == 0.0:
        return source.copy()

    if peak_ceiling is not None:
        peak = float(np.max(np.abs(source)))
        if peak > 0.0:
            allowed = 20.0 * np.log10(peak_ceiling / peak)
            if delta > allowed:
                delta = allowed

    return (source * np.float32(10.0 ** (delta / 20.0))).astype(np.float32)
