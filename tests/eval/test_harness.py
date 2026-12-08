"""T2 step 2.1: the runner scores clips, caches results, and refuses to guess."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval.asr import Transcript
from eval.fetch import FetchError
from eval.harness import config_digest, run_suite, select_clips, summarise
from eval.pipeline import GainSeparator, Passthrough

SR = 16_000


def write_wav(path: Path, seconds: float = 2.0, amplitude: float = 0.2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(seconds * SR)
    samples = amplitude * np.sin(2 * np.pi * 220.0 * np.arange(count) / SR)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(np.round(samples * 32767).astype("<i2").tobytes())
    return path


TRANSCRIPT = "one two three four five six seven eight"


def make_set(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    data_dir = tmp_path / "data"
    clips = []
    for clip_id, category, language in (
        ("lec-en-01", "lecture-music", "en"),
        ("spch-en-01", "speech-only", "en"),
        ("mus-nn-01", "music-only", "none"),
    ):
        write_wav(data_dir / "mixes" / f"{clip_id}.wav")
        entry = {
            "id": clip_id,
            "category": category,
            "language": language,
            "path": f"eval/data/mixes/{clip_id}.wav",
            "duration_s": 2.0,
            "sample_rate": SR,
            "channels": 1,
            "speakers": 0 if language == "none" else 1,
            "recipe": {"generator": "eval.mix"},
        }
        if language != "none":
            entry["transcript"] = TRANSCRIPT
        clips.append(entry)
    manifest = {"version": 1, "clips": clips}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, data_dir, manifest


class StubTranscriber:
    """Returns the texts it is given, so WER is decided by the stub and not by a model."""

    id = "stub:test:1"

    def __init__(self, input_text: str, output_text: str) -> None:
        self.texts = [input_text, output_text]
        self.calls = 0

    def transcribe(self, samples, sample_rate, *, language=None) -> Transcript:  # noqa: ANN001
        text = self.texts[min(self.calls, len(self.texts) - 1)]
        self.calls += 1
        return Transcript(text=text, language=language, duration_s=len(samples) / sample_rate)


def run(manifest_path: Path, data_dir: Path, manifest: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    out_dir = kwargs.pop("out_dir", manifest_path.parent / "run")
    lines: list[str] = []
    payload = run_suite(
        manifest,
        manifest_path=manifest_path,
        data_dir=data_dir,
        out_dir=out_dir,
        progress=lines.append,
        **kwargs,
    )
    payload["_lines"] = lines
    return payload


def test_passthrough_reports_the_calibration_numbers(tmp_path: Path) -> None:
    manifest_path, data_dir, manifest = make_set(tmp_path)
    payload = run(manifest_path, data_dir, manifest, pipeline=Passthrough(), wer=False)
    assert payload["summary"]["clips"] == 3
    assert all(row["level_change_db"] == 0.0 for row in payload["clips"])
    assert all(row["length_equal"] for row in payload["clips"])
    assert payload["summary"]["dropouts_total"] == 0
    assert payload["summary"]["wer_delta_mean_points"] is None  # not measured, not zero


def test_results_are_written_incrementally(tmp_path: Path) -> None:
    manifest_path, data_dir, manifest = make_set(tmp_path)
    run(manifest_path, data_dir, manifest, pipeline=Passthrough(), wer=False)
    written = json.loads((manifest_path.parent / "run" / "results.json").read_text(encoding="utf-8"))
    assert [row["id"] for row in written["clips"]] == ["lec-en-01", "spch-en-01", "mus-nn-01"]
    assert written["config"]["pipeline"] == "passthrough"
    assert written["config"]["wer"] is False


def test_a_known_gain_is_measured_on_every_clip(tmp_path: Path) -> None:
    manifest_path, data_dir, manifest = make_set(tmp_path)
    payload = run(
        manifest_path, data_dir, manifest, pipeline=GainSeparator(gain_db=-12.0), wer=False
    )
    assert all(row["level_change_db"] == pytest.approx(-12.0, abs=0.01) for row in payload["clips"])


def test_the_mute_control_is_detected_as_a_dropout(tmp_path: Path) -> None:
    # A harness that cannot see deliberate damage would also report a perfect model as perfect.
    from eval.pipeline import MuteSeparator

    manifest_path, data_dir, manifest = make_set(tmp_path)
    payload = run(
        manifest_path,
        data_dir,
        manifest,
        pipeline=MuteSeparator(at_s=0.5, duration_ms=400.0),
        wer=False,
    )
    assert all(row["artifacts"]["dropouts"] >= 1 for row in payload["clips"])
    assert all(row["length_equal"] for row in payload["clips"])
    assert payload["summary"]["dropouts_total"] >= 3


def test_resume_does_not_run_the_pipeline_for_clips_it_already_scored(tmp_path: Path) -> None:
    """A resume must save the expensive step, not just re-label its result.

    The cache was read *after* the pipeline ran, so an interrupted 50-clip run recomputed every
    clip it had already scored before reusing the number — the opposite of resuming.
    """

    class Counting(Passthrough):
        calls: int = 0

        def run(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
            type(self).calls += 1
            return super().run(samples, sample_rate)

    manifest_path, data_dir, manifest = make_set(tmp_path)
    out_dir = tmp_path / "run"

    first = Counting()
    run_suite(
        manifest,
        manifest_path=manifest_path,
        data_dir=data_dir,
        pipeline=first,
        out_dir=out_dir,
        wer=False,
        progress=lambda line: None,
    )
    assert first.calls == 3

    second = Counting()
    Counting.calls = 0
    lines: list[str] = []
    run_suite(
        manifest,
        manifest_path=manifest_path,
        data_dir=data_dir,
        pipeline=second,
        out_dir=out_dir,
        wer=False,
        progress=lines.append,
    )
    assert second.calls == 0  # nothing re-separated
    assert any("0 scored, 3 from cache" in line for line in lines)

    third = Counting()
    Counting.calls = 0
    run_suite(
        manifest,
        manifest_path=manifest_path,
        data_dir=data_dir,
        pipeline=third,
        out_dir=out_dir,
        wer=False,
        resume=False,
        progress=lambda line: None,
    )
    assert third.calls == 3  # --no-resume still means what it says


def test_resume_reuses_cached_clip_results(tmp_path: Path) -> None:
    manifest_path, data_dir, manifest = make_set(tmp_path)
    run(manifest_path, data_dir, manifest, pipeline=Passthrough(), wer=False)
    again = run(manifest_path, data_dir, manifest, pipeline=Passthrough(), wer=False)
    assert any("3 from cache" in line for line in again["_lines"])


def test_a_different_pipeline_does_not_reuse_the_cache(tmp_path: Path) -> None:
    manifest_path, data_dir, manifest = make_set(tmp_path)
    run(manifest_path, data_dir, manifest, pipeline=Passthrough(), wer=False)
    other = run(
        manifest_path, data_dir, manifest, pipeline=GainSeparator(gain_db=-6.0), wer=False
    )
    assert any("3 scored, 0 from cache" in line for line in other["_lines"])
    assert other["summary"]["clips"] == 3


def test_wer_is_measured_with_the_transcripts(tmp_path: Path) -> None:
    manifest_path, data_dir, manifest = make_set(tmp_path)
    transcriber = StubTranscriber(TRANSCRIPT, TRANSCRIPT)
    payload = run(
        manifest_path, data_dir, manifest, pipeline=Passthrough(), transcriber=transcriber, wer=True
    )
    scored = [row for row in payload["clips"] if "wer_delta_points" in row["wer"]]
    assert len(scored) == 2  # the music-only clip has no transcript to score against
    assert all(row["wer"]["wer_delta_points"] == 0.0 for row in scored)
    music_only = next(row for row in payload["clips"] if row["id"] == "mus-nn-01")
    assert "no reference transcript" in music_only["wer"]["wer_error"]


def test_degraded_output_shows_a_positive_wer_delta(tmp_path: Path) -> None:
    manifest_path, data_dir, manifest = make_set(tmp_path)
    transcriber = StubTranscriber(TRANSCRIPT, "one two three")
    payload = run(
        manifest_path, data_dir, manifest, pipeline=Passthrough(), transcriber=transcriber, wer=True
    )
    scored = [row for row in payload["clips"] if "wer_delta_points" in row["wer"]]
    assert scored[0]["wer"]["wer_delta_points"] > 0
    assert payload["summary"]["wer_delta_mean_points"] > 0


def test_selection_is_explicit_about_unknown_clips(tmp_path: Path) -> None:
    _, _, manifest = make_set(tmp_path)
    assert [clip["id"] for clip in select_clips(manifest, limit=2)] == ["lec-en-01", "spch-en-01"]
    assert [clip["id"] for clip in select_clips(manifest, categories=["music-only"])] == ["mus-nn-01"]
    with pytest.raises(FetchError):
        select_clips(manifest, clips=["lec-en-99"])


def test_summary_of_no_clips_invents_nothing() -> None:
    summary = summarise([])
    assert summary["clips"] == 0
    assert summary["wer_delta_mean_points"] is None
    assert summary["rtf_median"] is None


def test_config_digest_ignores_the_machine_but_not_the_settings(tmp_path: Path) -> None:
    manifest_path, _, _ = make_set(tmp_path)
    base = {
        "manifest_sha256": "a" * 64,
        "pipeline": "passthrough",
        "pipeline_version": "1",
        "pipeline_settings": {"name": "passthrough"},
        "asr": None,
        "wer": False,
        "platform": "here",
        "python": "3.11",
    }
    variant = dict(base, platform="somewhere else", python="3.12")
    assert config_digest(base) == config_digest(variant)
    assert config_digest(base) != config_digest(dict(base, wer=True))
