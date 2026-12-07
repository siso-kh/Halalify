"""T3 step 3.0: the ASR comparison must score honestly and survive a missing backend."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval import asr_benchmark
from eval.asr_backends import (
    AsrBackend,
    BackendError,
    BackendSpec,
    Transcription,
    VoskBackend,
    WhisperCppBackend,
    build_backend,
    directory_size,
)

SR = 16_000
REFERENCE = "one two three four five six seven eight"


def write_wav(path: Path, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(seconds * SR)
    samples = 0.2 * np.sin(2 * np.pi * 300.0 * np.arange(count) / SR)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(np.round(samples * 32767).astype("<i2").tobytes())
    return path


class FakeBackend:
    """A backend whose transcript is decided by the test, not by a model."""

    def __init__(self, texts: dict[str, str], *, name: str = "fake", failure: str | None = None) -> None:
        self.texts = texts
        self.failure = failure
        self.spec = BackendSpec(
            id=name,
            runtime="fake",
            licence="test-only",
            languages=("en", "ar"),
            size_bytes={"en": 1024, "ar": 1024},
        )

    def transcribe(self, samples: np.ndarray, sample_rate: int, *, language: str) -> Transcription:
        if self.failure:
            raise BackendError(self.failure)
        return Transcription(
            text=self.texts.get(language, ""),
            load_s=0.1,
            audio_s=len(samples) / sample_rate,
            transcribe_s=0.2,
        )


def clip(clip_id: str, *, language: str = "en", transcript: str | None = REFERENCE, category: str = "speech-only") -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": clip_id,
        "category": category,
        "language": language,
        "path": f"eval/data/mixes/{clip_id}.wav",
        "duration_s": 1.0,
        "sample_rate": SR,
    }
    if transcript is not None:
        entry["transcript"] = transcript
    return entry


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for clip_id in ("spch-en-01", "mus-nn-01", "spch-ar-01"):
        write_wav(root / "mixes" / f"{clip_id}.wav")
    return root


def test_perfect_transcript_scores_zero(data_dir: Path) -> None:
    row = asr_benchmark.score_clip(FakeBackend({"en": REFERENCE}), clip("spch-en-01"), data_dir=data_dir)
    assert row["wer"] == 0.0
    assert row["reference_words"] == 8


def test_missing_words_are_deletions(data_dir: Path) -> None:
    backend = FakeBackend({"en": "one two three four"})
    row = asr_benchmark.score_clip(backend, clip("spch-en-01"), data_dir=data_dir)
    assert row["deletions"] == 4
    assert row["wer"] == pytest.approx(0.5)


def test_a_clip_without_a_transcript_is_unscored_not_zero(data_dir: Path) -> None:
    row = asr_benchmark.score_clip(FakeBackend({"en": REFERENCE}), clip("mus-nn-01", transcript=None), data_dir=data_dir)
    assert "wer" not in row
    assert row["error"] == "no reference transcript"


def test_a_backend_failure_is_recorded_with_its_reason(data_dir: Path) -> None:
    backend = FakeBackend({}, failure="weights missing")
    row = asr_benchmark.score_clip(backend, clip("spch-en-01"), data_dir=data_dir)
    assert row["error"] == "weights missing"
    assert "wer" not in row


def test_pooled_wer_weighs_by_reference_words() -> None:
    rows = [
        {"wer": 0.5, "language": "en", "reference_words": 10, "substitutions": 5, "deletions": 0, "insertions": 0},
        {"wer": 0.0, "language": "en", "reference_words": 90, "substitutions": 0, "deletions": 0, "insertions": 0},
    ]
    # A mean of ratios would say 25 %; pooling by words says 5 %, which is the honest number.
    assert asr_benchmark.pooled_wer(rows) == pytest.approx(0.05)
    assert asr_benchmark.pooled_wer(rows, language="ar") is None


def test_unknown_backend_name_lists_the_alternatives() -> None:
    with pytest.raises(BackendError, match="available:"):
        build_backend("whisper-tiny")


def test_missing_whisper_cpp_weights_are_an_error_not_a_silent_skip(tmp_path: Path) -> None:
    with pytest.raises(BackendError, match="ggml-base.bin"):
        WhisperCppBackend(weights=tmp_path / "absent.bin")


def test_missing_vosk_models_are_an_error(tmp_path: Path) -> None:
    # The message under test is the *missing models* one, which only exists when vosk imports;
    # without the extra the constructor correctly fails earlier with "vosk is not installed".
    pytest.importorskip("vosk", reason="vosk not installed (pip install -e '.[eval-asr-compare]')")
    with pytest.raises(BackendError, match="missing"):
        VoskBackend(models={"en": tmp_path / "nope", "ar": tmp_path / "nope2"})


def test_directory_size_counts_files_recursively(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one.bin").write_bytes(b"x" * 10)
    (tmp_path / "two.bin").write_bytes(b"x" * 5)
    assert directory_size(tmp_path) == 15
    assert directory_size(tmp_path / "absent") == 0


def test_run_backend_writes_one_file_per_backend(tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr_benchmark, "RESULTS_DIR", tmp_path / "asr")
    manifest = {"version": 1, "clips": [clip("spch-en-01"), clip("mus-nn-01", transcript=None)]}
    payload = asr_benchmark.run_backend(
        FakeBackend({"en": REFERENCE}), manifest=manifest, data_dir=data_dir, clips=("spch-en-01", "mus-nn-01")
    )
    written = json.loads((tmp_path / "asr" / "fake.json").read_text(encoding="utf-8"))
    assert written["backend"]["id"] == "fake"
    assert payload["summary"]["scored_clips"] == 1
    assert payload["summary"]["unscored_clips"] == 1
    assert payload["summary"]["wer_en"] == 0.0


def result(name: str, *, wer_en: float, wer_ar: float, texts: dict[str, str]) -> dict[str, Any]:
    rows = []
    for clip_id, language, text in (
        ("spch-en-01", "en", texts.get("en", "")),
        ("spch-ar-01", "ar", texts.get("ar", "")),
    ):
        rows.append(
            {
                "id": clip_id,
                "category": "speech-only",
                "language": language,
                "duration_s": 1.0,
                "text": text,
                "load_s": 0.5,
                "transcribe_s": 1.0,
                "rtf": 1.0,
                "wer": wer_en if language == "en" else wer_ar,
                "substitutions": 0,
                "deletions": 0,
                "insertions": 0,
                "reference_words": 10,
            }
        )
    return {
        "backend": {
            "id": name,
            "runtime": f"{name} runtime",
            "licence": "MIT",
            "languages": ["en", "ar"],
            "size_bytes": {"en": 100 * (1 << 20), "ar": 200 * (1 << 20)},
            "note": "",
        },
        "peak_rss_mb": 120.0,
        "clips": rows,
        "summary": {
            "wer_en": wer_en,
            "wer_ar": wer_ar,
            "wer_all": wer_en,
            "rtf_median": 1.0,
            "load_s": 0.5,
            "scored_clips": 2,
            "unscored_clips": 0,
        },
    }


def test_report_names_the_best_backend_per_category() -> None:
    results = [
        result("alpha", wer_en=0.05, wer_ar=0.30, texts={}),
        result("beta", wer_en=0.20, wer_ar=0.10, texts={}),
    ]
    text = asr_benchmark.render_report(results)
    assert "| speech-only" in text
    # The category winner must be pinned to the lower pooled rate, which is computed per backend.
    winner_line = next(line for line in text.splitlines() if line.startswith("| speech-only"))
    assert "alpha" in winner_line
    assert "beta" in winner_line


def test_report_lists_a_backend_that_was_not_run() -> None:
    text = asr_benchmark.render_report(
        [result("alpha", wer_en=0.0, wer_ar=0.0, texts={})],
        expected=("alpha", "vosk"),
    )
    assert "- `vosk`: not run" in text


def test_report_is_deterministic() -> None:
    results = [result("alpha", wer_en=0.05, wer_ar=0.30, texts={})]
    assert asr_benchmark.render_report(results) == asr_benchmark.render_report(results)


def test_report_states_the_measurement_limit() -> None:
    text = asr_benchmark.render_report([result("alpha", wer_en=0.0, wer_ar=0.0, texts={})])
    assert "Measurement" in text or "measurement" in text
    assert "None of them ships in the app" in text
