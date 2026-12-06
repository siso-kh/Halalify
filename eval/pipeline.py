"""The separation contract the harness scores, plus two reference implementations (T2 step 2.1).

The harness must be able to score *anything* — a passthrough, a fake, a Demucs run, the Android
export — without knowing what it is. So a pipeline is only this: a name, a version, and a call
that takes mono float32 samples with their sample rate and returns samples of the *same length*.

The length rule is enforced by the runner rather than trusted, because every downstream metric
(dropouts, WER against a transcript with one timeline) assumes the output lines up with the input
sample for sample. A separator that shortens its output is a bug, and the harness says so instead
of scoring a misaligned result.

Two implementations ship here:

* :class:`Passthrough` — returns the input unchanged. It is the calibration baseline: with it,
  attenuation must be 0 dB, speech preservation 0 dB, artifacts 0, and WER delta exactly 0. If
  those are not the measured numbers, the metric code is wrong and no model result can be
  believed (T2 step 2.6).
* :class:`GainSeparator` — applies a known gain. It is a *fake* whose true answer is known, so the
  metrics can be tested end to end against an expected dB value before a model is involved.

Nothing here is part of the shipped engine; the real backend arrives in T3/T4 behind this same
protocol.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .speech_bank import decode_mono


@runtime_checkable
class Pipeline(Protocol):
    """Anything the harness can score: audio in, the same number of samples out."""

    name: str
    version: str

    def run(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:  # pragma: no cover
        ...


@dataclass(frozen=True)
class Passthrough:
    """The identity pipeline: the calibration baseline (must measure 0 dB / 0 error)."""

    name: str = "passthrough"
    version: str = "1"

    def run(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        return np.array(samples, dtype=np.float32, copy=True)


@dataclass(frozen=True)
class GainSeparator:
    """A stand-in separator with a known answer: attenuates everything by `gain_db`.

    Attenuating music by a flat gain is not a good separator, but it *is* a result whose true
    attenuation and true speech damage are known to the last decimal, which is exactly what a
    metric implementation has to be checked against first.
    """

    gain_db: float = -12.0
    name: str = field(default="gain-separator", init=False)
    version: str = "1"

    def run(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        gain = np.float32(10.0 ** (self.gain_db / 20.0))
        return np.asarray(samples, dtype=np.float32) * gain


@dataclass(frozen=True)
class MuteSeparator:
    """A deliberately damaging pipeline: mutes one window in the middle of the clip.

    The passthrough proves the harness can report *no* damage. This proves it can report damage:
    on a clip with a reference transcript a muted second must raise WER, and the dropout detector
    must see the hole. Without this control, a harness that silently measured nothing would look
    exactly like a harness that measured perfection (T2 step 2.6).
    """

    at_s: float = 0.5
    duration_ms: float = 400.0
    name: str = field(default="mute-control", init=False)
    version: str = "1"

    def run(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        result = np.array(samples, dtype=np.float32, copy=True)
        start = max(0, int(self.at_s * sample_rate))
        stop = min(len(result), start + int(self.duration_ms * sample_rate / 1000.0))
        result[start:stop] = 0.0
        return result


def pipeline_id(pipeline: Pipeline, sample_rate: int) -> str:
    """A short stable token for the run id: which pipeline, at which rate.

    It goes in directory names, so it is a slug — not the pipeline's free-form version string.
    """
    slug = "".join(character if character.isalnum() else "-" for character in pipeline.name.lower())
    slug = "-".join(part for part in slug.split("-") if part) or "pipeline"
    token = f"{slug}-v{pipeline.version}-{sample_rate}"
    if hasattr(pipeline, "gain_db"):
        token += f"-{float(pipeline.gain_db):+.0f}db"
    if hasattr(pipeline, "duration_ms"):
        token += f"-{float(pipeline.duration_ms):.0f}ms"
    return token


def audio_sha256(samples: np.ndarray, sample_rate: int) -> str:
    """Hash of the audio bytes plus the rate: the cache key for a clip's result."""
    digest = hashlib.sha256()
    digest.update(str(sample_rate).encode("ascii"))
    digest.update(np.ascontiguousarray(samples, dtype="<f4").tobytes())
    return digest.hexdigest()


def load_clip(path: Path, sample_rate: int) -> np.ndarray:
    """Decode a clip at its own rate, as the manifest recorded it."""
    if not path.is_file():
        raise FileNotFoundError(f"clip not found: {path}")
    return decode_mono(path, sample_rate)


def clip_path(manifest_clip: dict, data_dir: Path) -> Path:
    """Where the audio is: generated clips follow the data directory being scored.

    Same rule as the dataset report (D-003): `eval/data` is rebuilt, never committed, so a
    manifest path under `mixes/` is resolved against whichever data directory is in use, while a
    user clip under `eval/local/` keeps its own committed path.
    """
    path = Path(manifest_clip["path"])
    if "mixes" in path.parts:
        return data_dir / "mixes" / path.name
    return path
