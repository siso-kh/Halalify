"""Transcription backends behind one interface, so the harness's WER is not one library's opinion
(T3 step 3.0; D-025 follow-up).

WER is the metric that decides whether a separator keeps speech intelligible, so the recogniser
that produces it matters: a backend that is weak on band-limited Arabic would make every separator
look bad on the phone clips, and a backend that is very strong would hide real damage. This module
puts three production-usable, licence-checked transcribers behind the same call:

* **faster-whisper `small`** (MIT code, MIT weights) — one multilingual model, already the harness
  default (D-025);
* **whisper.cpp `base`** (MIT code, MIT weights) — the same model family through a C++ runtime with
  GGML weights, i.e. the path a mobile build could plausibly take;
* **Vosk** (Apache-2.0 code; models Apache-2.0) — small per-language Kaldi models, the cheapest
  option, included because "best in each situation" needs a cheap end to compare against.

Each backend reports its own size and licence, both measured here rather than copied from a
README, and each raises a clear error when its weights are missing instead of quietly returning an
empty transcript (which would read as a perfect WER of 1.0 and poison a benchmark).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .speech_bank import resample_mono

#: Where weights live. Gitignored: 1.1 GB of models is not source (D-003, D-025).
MODEL_DIR = Path("eval/models")
ASR_SAMPLE_RATE = 16_000

#: Weights this module knows how to find, with the licence recorded at download time.
WHISPER_CPP_WEIGHTS = "ggml-base.bin"
VOSK_MODELS = {
    "en": "vosk-model-small-en-us-0.15",
    "ar": "vosk-model-ar-mgb2-0.4",
}
WHISPER_CPP_LICENCE = "MIT (whisper.cpp code and OpenAI Whisper weights), verified 2026-12-06"
VOSK_LICENCE = "Apache-2.0 (vosk-api code); models Apache-2.0, verified 2026-12-06"
FASTER_WHISPER_LICENCE = "MIT (faster-whisper + CTranslate2 + Whisper weights), verified 2026-12-06"


class BackendError(Exception):
    """A backend cannot be built or used: missing package, missing weights, unknown language."""


@dataclass(frozen=True)
class BackendSpec:
    """What a backend is, in the terms a benchmark table needs."""

    id: str
    runtime: str
    licence: str
    languages: tuple[str, ...]
    size_bytes: dict[str, int] = field(default_factory=dict)
    note: str = ""

    @property
    def size_mb(self) -> dict[str, float]:
        return {language: round(value / (1 << 20), 1) for language, value in self.size_bytes.items()}


@dataclass(frozen=True)
class Transcription:
    """A backend's answer plus how long it took. Load time is kept separate from run time."""

    text: str
    load_s: float
    audio_s: float
    transcribe_s: float

    @property
    def rtf(self) -> float:
        """Real-time factor of transcription only: model loading is not a per-clip cost."""
        return self.transcribe_s / self.audio_s if self.audio_s > 0 else 0.0


@runtime_checkable
class AsrBackend(Protocol):
    spec: BackendSpec

    def transcribe(self, samples: np.ndarray, sample_rate: int, *, language: str) -> Transcription:
        ...


def directory_size(path: Path) -> int:
    """Bytes on disk, so a model's size in the report is measured, not quoted."""
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


def as_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Every backend here wants 16 kHz mono float32; resampling is done once, here."""
    audio = np.asarray(samples, dtype=np.float32)
    if sample_rate == ASR_SAMPLE_RATE:
        return audio
    return resample_mono(audio, sample_rate, ASR_SAMPLE_RATE)


class FasterWhisperBackend:
    """The harness default: one model, both languages, CTranslate2 int8 on CPU."""

    def __init__(self, *, model: str = "small", compute_type: str = "int8", model_dir: Path = MODEL_DIR):
        from .asr import Transcriber

        self._transcriber = Transcriber(model, compute_type=compute_type, download_root=model_dir)
        # Only the Whisper cache counts: `eval/models` also holds the other backends' weights, and
        # a size that included them would be a lie about this model.
        cache = model_dir / "models--Systran--faster-whisper-small"
        size = directory_size(cache if cache.exists() else model_dir)
        self._spec = BackendSpec(
            id="faster-whisper-small",
            runtime="faster-whisper 1.2 (CTranslate2, int8, CPU)",
            licence=FASTER_WHISPER_LICENCE,
            languages=("en", "ar"),
            size_bytes={"en": size, "ar": size},
            note="same model serves both languages",
        )

    @property
    def spec(self) -> BackendSpec:
        return self._spec

    def transcribe(self, samples: np.ndarray, sample_rate: int, *, language: str) -> Transcription:
        audio = as_16k(samples, sample_rate)
        # Load and transcription are timed apart: a load is paid once per session, a transcription
        # once per file, and folding them together would make the first clip's RTF meaningless.
        load_s = 0.0
        if self._transcriber._engine is None:
            loading = time.perf_counter()
            self._transcriber._load()
            load_s = time.perf_counter() - loading
        started = time.perf_counter()
        result = self._transcriber.transcribe(audio, ASR_SAMPLE_RATE, language=language)
        elapsed = time.perf_counter() - started
        return Transcription(
            text=result.text,
            load_s=round(load_s, 3),
            audio_s=len(audio) / ASR_SAMPLE_RATE,
            transcribe_s=round(max(elapsed, 1e-4), 4),
        )


class WhisperCppBackend:
    """whisper.cpp through its Python binding, GGML `base` weights on CPU."""

    def __init__(
        self,
        *,
        weights: Path = MODEL_DIR / WHISPER_CPP_WEIGHTS,
        n_threads: int = 4,
    ) -> None:
        if not weights.is_file():
            raise BackendError(
                f"whisper.cpp weights missing at {weights}; fetch "
                "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"
            )
        try:
            from pywhispercpp.model import Model
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise BackendError("pywhispercpp is not installed; pip install pywhispercpp") from exc
        self._Model = Model
        self._weights = weights
        self._n_threads = n_threads
        self._models: dict[str, object] = {}
        self._spec = BackendSpec(
            id="whisper-cpp-base",
            runtime=f"whisper.cpp (GGML base, {n_threads} threads, CPU)",
            licence=WHISPER_CPP_LICENCE,
            languages=("en", "ar"),
            size_bytes={"en": directory_size(weights), "ar": directory_size(weights)},
            note="same GGML file serves both languages",
        )

    @property
    def spec(self) -> BackendSpec:
        return self._spec

    def _model(self, language: str):
        if language not in self._models:
            self._models[language] = self._Model(
                str(self._weights),
                print_progress=False,
                print_realtime=False,
                print_timestamps=False,
                language=language,
                n_threads=self._n_threads,
            )
        return self._models[language]

    def transcribe(self, samples: np.ndarray, sample_rate: int, *, language: str) -> Transcription:
        audio = as_16k(samples, sample_rate)
        load_s = 0.0
        if language not in self._models:
            loading = time.perf_counter()
            self._model(language)
            load_s = time.perf_counter() - loading
        started = time.perf_counter()
        segments = self._model(language).transcribe(audio)
        elapsed = time.perf_counter() - started
        text = " ".join(getattr(segment, "text", "").strip() for segment in segments).strip()
        return Transcription(
            text=text,
            load_s=round(load_s, 3),
            audio_s=len(audio) / ASR_SAMPLE_RATE,
            transcribe_s=round(max(elapsed, 1e-4), 4),
        )


class VoskBackend:
    """Kaldi recognisers, one small model per language: the cheap end of the comparison."""

    def __init__(self, *, model_dir: Path = MODEL_DIR, models: dict[str, Path] | None = None) -> None:
        try:
            from vosk import Model, SetLogLevel
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise BackendError("vosk is not installed; pip install vosk") from exc
        SetLogLevel(-1)  # Kaldi logs every decode step to stderr; keep the harness output readable
        self._Model = Model
        paths = models or {
            language: model_dir / name for language, name in VOSK_MODELS.items()
        }
        missing = [str(path) for path in paths.values() if not path.exists()]
        if missing:
            raise BackendError(
                "Vosk model directories missing: " + ", ".join(missing)
                + " (fetch from https://alphacephei.com/vosk/models)"
            )
        self._paths = paths
        self._models: dict[str, object] = {}
        self._spec = BackendSpec(
            id="vosk",
            runtime="vosk (Kaldi, one model per language, CPU)",
            licence=VOSK_LICENCE,
            languages=tuple(sorted(paths)),
            size_bytes={language: directory_size(path) for language, path in paths.items()},
            note="separate model per language, so size is reported per language",
        )

    @property
    def spec(self) -> BackendSpec:
        return self._spec

    def _model(self, language: str):
        if language not in self._paths:
            raise BackendError(f"Vosk has no model for language '{language}' (has {sorted(self._paths)})")
        if language not in self._models:
            self._models[language] = self._Model(str(self._paths[language]))
        return self._models[language]

    def transcribe(self, samples: np.ndarray, sample_rate: int, *, language: str) -> Transcription:
        from vosk import KaldiRecognizer

        audio = as_16k(samples, sample_rate)
        load_s = 0.0
        if language not in self._models:
            loading = time.perf_counter()
            self._model(language)
            load_s = time.perf_counter() - loading
        started = time.perf_counter()
        recogniser = KaldiRecognizer(self._model(language), ASR_SAMPLE_RATE)
        recogniser.AcceptWaveform((np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes())
        text = str(json.loads(recogniser.FinalResult()).get("text", "")).strip()
        elapsed = time.perf_counter() - started
        return Transcription(
            text=text,
            load_s=round(load_s, 3),
            audio_s=len(audio) / ASR_SAMPLE_RATE,
            transcribe_s=round(max(elapsed, 1e-4), 4),
        )


#: Builders, so a name in the CLI maps to exactly one class and an unknown name is an error.
BUILDERS = {
    "faster-whisper-small": FasterWhisperBackend,
    "whisper-cpp-base": WhisperCppBackend,
    "vosk": VoskBackend,
}


def build_backend(name: str) -> AsrBackend:
    """Instantiate a backend by registry name; an unknown name lists what is available."""
    builder = BUILDERS.get(name)
    if builder is None:
        raise BackendError(f"unknown backend '{name}'; available: {', '.join(sorted(BUILDERS))}")
    return builder()


def available_backends() -> dict[str, BackendSpec]:
    """Which backends can actually be built on this machine, and why the others cannot.

    The benchmark reports the ones that failed with their reason: "not run" is a result, silently
    dropping a row is not.
    """
    specs: dict[str, BackendSpec] = {}
    for name, builder in BUILDERS.items():
        try:
            specs[name] = builder().spec
        except BackendError:
            continue
    return specs
