"""Synthesised music beds (T1 step 1.4).

Why generate the music instead of downloading some: a bed we synthesise has known content, so
"this clip has music at −5 dB SNR and the model removed 23 dB of it" is a measurement, not an
estimate. It is also licence-free by construction (D-017), which matters because no permissive
music corpus covers the rhythmic/pitched interference we need.

Four families, each covering a different way music interferes with speech:

* `percussion-bass` — transients plus a low bass line: the gate must not punch holes at kicks.
* `pad-chords` — sustained harmonies overlapping the speech formants: the hard spectral case.
* `pluck-oud` — Karplus-Strong plucks in a maqam-flavoured scale: pitched, decaying interference.
* `bowed-strings` — bowed drones with vibrato: steady energy right where vowels live.

Everything is 48 kHz mono, seeded, peak-normalised to −3 dBFS, and exactly the requested length.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .fetch import FetchError, resolve_data_dir

BED_SR = 48_000
FAMILIES = ("percussion-bass", "pad-chords", "pluck-oud", "bowed-strings")
BEDS_PER_FAMILY = 6
DEFAULT_SECONDS = 40.0
TARGET_PEAK_DBFS = -3.0
INDEX_NAME = "index.json"

#: Hijaz-flavoured scale (semitone offsets), used by the pitched families so the music sits in
#: the same frequency region as Arabic speech rather than a major scale.
SCALE = (0, 1, 4, 5, 7, 8, 11)


def midi_to_hz(note: float) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def _envelope(count: int, attack: float, release: float, sr: int = BED_SR) -> np.ndarray:
    """Linear attack, exponential-ish release, always exactly `count` samples long."""
    attack_n = max(1, min(count, int(attack * sr)))
    release_n = max(1, min(count - attack_n, int(release * sr)))
    sustain_n = count - attack_n - release_n
    shape = np.concatenate(
        [
            np.linspace(0.0, 1.0, attack_n, endpoint=False),
            np.ones(max(0, sustain_n), dtype=np.float64),
            np.linspace(1.0, 0.0, release_n),
        ]
    )
    if len(shape) < count:
        shape = np.pad(shape, (0, count - len(shape)))
    return shape[:count]


def _add(buffer: np.ndarray, start: int, samples: np.ndarray) -> None:
    """Add `samples` into `buffer` at `start`, clipping the tail at the buffer end."""
    if start >= len(buffer):
        return
    end = min(len(buffer), start + len(samples))
    buffer[start:end] += samples[: end - start]


def _lowpass(signal: np.ndarray, cutoff_hz: float, order: int = 2, sr: int = BED_SR) -> np.ndarray:
    """Butterworth-shaped low-pass applied in the frequency domain.

    A per-sample IIR loop over 1.9 M samples is far too slow in pure Python, and the beds are
    long stationary signals, so shaping the spectrum directly is both faster and audibly
    equivalent for this purpose.
    """
    spectrum = np.fft.rfft(signal)
    frequencies = np.fft.rfftfreq(len(signal), 1.0 / sr)
    gain = 1.0 / np.sqrt(1.0 + (np.maximum(frequencies, 1e-9) / cutoff_hz) ** (2 * order))
    return np.fft.irfft(spectrum * gain, n=len(signal))


def _sawtooth(frequency: np.ndarray | float, count: int) -> np.ndarray:
    """Sawtooth from an instantaneous-frequency curve (a scalar or one value per sample)."""
    instantaneous = np.full(count, float(frequency)) if np.isscalar(frequency) else np.asarray(frequency, dtype=np.float64)
    phase = np.cumsum(instantaneous / BED_SR)
    return 2.0 * (phase % 1.0) - 1.0


def _pluck(frequency: float, count: int, rng: np.random.Generator, decay: float = 0.996) -> np.ndarray:
    """Karplus-Strong: a noise burst circulated through a delay line, one period per block.

    Block-at-a-time is the same recurrence as the sample loop, but 200 numpy operations
    instead of 48 000 Python iterations.
    """
    period = max(2, int(round(BED_SR / frequency)))
    line = rng.uniform(-1.0, 1.0, period)
    blocks = int(np.ceil(count / period))
    out = np.empty(blocks * period)
    for block in range(blocks):
        out[block * period : (block + 1) * period] = line
        line = decay * 0.5 * (line + np.roll(line, -1))
    return out[:count]


# -- families ----------------------------------------------------------------


def percussion_bass(rng: np.random.Generator, seconds: float) -> np.ndarray:
    count = int(round(seconds * BED_SR))
    buffer = np.zeros(count)
    bpm = rng.uniform(88.0, 120.0)
    step = 60.0 / bpm / 4.0  # sixteenth note
    root = rng.integers(28, 40)  # bass register

    for bar in range(int(np.ceil(seconds / (step * 16)))):
        for step_index in range(16):
            start = int(round((bar * 16 + step_index) * step * BED_SR))
            if start >= count:
                break
            if step_index in (0, 6, 10):
                length = int(0.35 * BED_SR)
                t = np.arange(length) / BED_SR
                sweep = 120.0 * np.exp(-18.0 * t) + 48.0
                kick = np.sin(2 * np.pi * np.cumsum(sweep) / BED_SR) * np.exp(-9.0 * t)
                _add(buffer, start, 0.9 * kick)
            if step_index in (4, 12):
                length = int(0.18 * BED_SR)
                noise = rng.standard_normal(length)
                noise = noise - _lowpass(noise, 1800.0)
                _add(buffer, start, 0.35 * noise * np.exp(-np.linspace(0, 12, len(noise))))
            if step_index % 2 == 0:
                length = int(0.05 * BED_SR)
                hat = rng.standard_normal(length)
                hat = hat - _lowpass(hat, 7000.0)
                _add(buffer, start, 0.08 * hat * np.exp(-np.linspace(0, 20, len(hat))))
        # two bass notes per bar on the hijaz root
        for offset, note in ((0, 0), (8, 5)):
            start = int(round((bar * 16 + offset) * step * BED_SR))
            length = int(round(step * 7 * BED_SR))
            t = np.arange(length) / BED_SR
            frequency = midi_to_hz(root + note)
            tone = 0.5 * np.sin(2 * np.pi * frequency * t) + 0.3 * _sawtooth(frequency, length)
            _add(buffer, start, 0.35 * tone * _envelope(length, 0.01, 0.2))
    return buffer


def pad_chords(rng: np.random.Generator, seconds: float) -> np.ndarray:
    count = int(round(seconds * BED_SR))
    buffer = np.zeros(count)
    root = rng.integers(45, 57)
    chord_len = rng.uniform(2.4, 4.0)
    progression = ((0, 3, 7), (0, 4, 8), (0, 3, 8), (0, 5, 7))
    index = 0
    while index * chord_len < seconds:
        chord = progression[index % len(progression)]
        start = int(round(index * chord_len * BED_SR))
        length = int(round(chord_len * 1.15 * BED_SR))
        t = np.arange(length) / BED_SR
        voice = np.zeros(length)
        for offset in chord:
            frequency = midi_to_hz(root + offset + 12)
            detune = rng.uniform(-3.0, 3.0)
            vibrato = 1.0 + 0.002 * np.sin(2 * np.pi * 4.5 * t)
            for sign in (-1.0, 1.0):
                voice += 0.35 * np.sin(2 * np.pi * (frequency + sign * detune) * t * vibrato)
        voice = _lowpass(voice, 2600.0)
        _add(buffer, start, 0.30 * voice * _envelope(length, 0.5, 0.8))
        index += 1
    return buffer


def pluck_oud(rng: np.random.Generator, seconds: float) -> np.ndarray:
    count = int(round(seconds * BED_SR))
    buffer = np.zeros(count)
    root = rng.integers(52, 62)
    note_len = 60.0 / rng.uniform(90.0, 126.0) / 2.0  # eighth note
    pattern = (0, 4, 7, 3, 8, 4, 11, 7, 0, 5, 8, 4, 7, 3, 4, 0)
    index = 0
    while index * note_len < seconds:
        offset = pattern[index % len(pattern)]
        start = int(round(index * note_len * BED_SR))
        length = int(round(note_len * 3.5 * BED_SR))
        frequency = midi_to_hz(root + offset)
        _add(buffer, start, 0.22 * _pluck(frequency, length, rng))
        if index % 8 == 0:  # strum the chord
            for extra in (3, 7):
                _add(buffer, start + int(0.012 * BED_SR), 0.14 * _pluck(midi_to_hz(root + extra), length, rng))
        index += 1
    return buffer


def bowed_strings(rng: np.random.Generator, seconds: float) -> np.ndarray:
    count = int(round(seconds * BED_SR))
    buffer = np.zeros(count)
    root = rng.integers(45, 55)
    t = np.arange(count) / BED_SR
    # A drone on root + fifth: a steady bed under the speech, with slow vibrato.
    for offset, level in ((0, 0.5), (7, 0.35), (12, 0.2)):
        frequency = midi_to_hz(root + offset)
        vibrato = 1.0 + 0.004 * np.sin(2 * np.pi * 5.2 * t)
        voice = _sawtooth(frequency * vibrato, count)
        voice = _lowpass(voice, 1400.0 + 300.0 * offset)
        buffer += level * voice
    # Slow swell so the level is not constant over the clip.
    swell = 0.75 + 0.25 * np.sin(2 * np.pi * t / max(2.0, seconds / 3.0))
    return buffer * swell


BUILDERS = {
    "percussion-bass": percussion_bass,
    "pad-chords": pad_chords,
    "pluck-oud": pluck_oud,
    "bowed-strings": bowed_strings,
}


# -- writing -----------------------------------------------------------------


def normalise_dbfs(samples: np.ndarray, peak_dbfs: float = TARGET_PEAK_DBFS) -> np.ndarray:
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 0:
        return samples.astype(np.float32)
    target = 10 ** (peak_dbfs / 20.0)
    return (samples * (target / peak)).astype(np.float32)


def make_bed(family: str, *, seed: int, seconds: float = DEFAULT_SECONDS) -> np.ndarray:
    """One bed, exactly `seconds` long at `BED_SR`, peak-normalised and free of NaN."""
    if family not in BUILDERS:
        raise FetchError(f"unknown music family {family!r}; known: {', '.join(FAMILIES)}")
    if seconds <= 0:
        raise FetchError("bed length must be positive")
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    samples = BUILDERS[family](rng, seconds)
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    expected = int(round(seconds * BED_SR))
    samples = samples[:expected] if len(samples) > expected else np.pad(samples, (0, expected - len(samples)))
    return normalise_dbfs(samples)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = BED_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def build_beds(
    data_dir: Path,
    *,
    seconds: float = DEFAULT_SECONDS,
    seed: int = 7,
    force: bool = False,
    progress: bool = True,
) -> Path:
    """Write every family's beds plus `index.json`. Idempotent unless `force`."""
    music_dir = data_dir / "music"
    index_path = music_dir / INDEX_NAME
    if index_path.exists() and not force:
        if progress:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            print(f"music: already built ({len(existing['beds'])} beds) in {music_dir}")
        return index_path

    entries = []
    for family in FAMILIES:
        for number in range(1, BEDS_PER_FAMILY + 1):
            bed_id = f"bed-{family}-{number:02d}"
            samples = make_bed(family, seed=seed * 100 + number, seconds=seconds)
            relative = Path("music") / f"{bed_id}.wav"
            write_wav(data_dir / relative, samples)
            entries.append(
                {
                    "id": bed_id,
                    "family": family,
                    "seed": seed * 100 + number,
                    "path": str(Path("eval") / "data" / relative),
                    "duration_s": round(len(samples) / BED_SR, 3),
                    "sample_rate": BED_SR,
                    "channels": 1,
                    "peak_dbfs": round(20 * np.log10(max(float(np.max(np.abs(samples))), 1e-9)), 2),
                    "checksum_sha256": hashlib.sha256((data_dir / relative).read_bytes()).hexdigest(),
                }
            )
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(
        json.dumps(
            {"version": 1, "seconds": seconds, "seed": seed, "families": list(FAMILIES), "beds": entries},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if progress:
        print(f"music: {len(entries)} beds, {seconds:.0f} s each, in {music_dir}")
    return index_path


def load_index(data_dir: Path) -> list[dict]:
    path = data_dir / "music" / INDEX_NAME
    if not path.exists():
        raise FetchError(f"no music beds at {path}; run `python -m eval.music --make`")
    return json.loads(path.read_text(encoding="utf-8"))["beds"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eval.music", description="Generate the evaluation's synthetic music beds."
    )
    parser.add_argument("--make", action="store_true", help="generate the beds")
    parser.add_argument("--list", action="store_true", help="list the families and exit")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="bed length")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--data-dir")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.list or not args.make:
        print("families:")
        for family in FAMILIES:
            print(f"  {family}  ({BEDS_PER_FAMILY} beds)")
        return 0

    try:
        data_dir = resolve_data_dir(args.data_dir)
        index_path = build_beds(
            data_dir, seconds=args.seconds, seed=args.seed, force=args.force, progress=not args.quiet
        )
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    beds = json.loads(index_path.read_text(encoding="utf-8"))["beds"]
    print(f"music: {len(beds)} beds ready in {index_path.parent}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
