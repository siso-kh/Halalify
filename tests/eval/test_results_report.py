"""T2 step 2.4: the report shows what was measured, counts what was not, and invents nothing."""

from __future__ import annotations

from typing import Any

from eval.results_report import render


def row(clip_id: str, category: str, *, level: float = 0.0, delta: float | None = 0.0, **extra: Any):
    entry: dict[str, Any] = {
        "id": clip_id,
        "category": category,
        "language": "en",
        "duration_s": 20.0,
        "sample_rate": 16_000,
        "level_change_db": level,
        "length_equal": True,
        "rtf": 0.02,
        "artifacts": {
            "clipping_ratio": 0.0,
            "clipped_samples": 0,
            "peak": 0.5,
            "dc_offset": 0.0,
            "dropouts": 0,
            "longest_dropout_s": 0.0,
            "discontinuities": 0,
        },
    }
    if delta is not None:
        entry["wer"] = {
            "wer_input": 0.1,
            "wer_output": 0.1 + delta / 100.0,
            "wer_delta_points": delta,
            "wer_reference_words": 40,
        }
    entry.update(extra)
    return entry


def payload(rows: list[dict[str, Any]], *, wer: bool = True) -> dict[str, Any]:
    deltas = [row["wer"]["wer_delta_points"] for row in rows if "wer_delta_points" in row.get("wer", {})]
    return {
        "run_id": "20261206T120000Z-abc1234-deadbeef",
        "started_utc": "2026-12-06T12:00:00+00:00",
        "finished_utc": "2026-12-06T12:05:00+00:00",
        "config": {
            "manifest": "eval/manifest.json",
            "manifest_sha256": "f" * 64,
            "pipeline": "passthrough",
            "pipeline_version": "1",
            "pipeline_settings": {"name": "passthrough", "version": "1"},
            "asr": "faster-whisper:small:int8" if wer else None,
            "wer": wer,
            "git_sha": "abc1234",
            "python": "3.11.9",
            "platform": "Linux",
        },
        "clips": rows,
        "summary": {
            "clips": len(rows),
            "clips_scored_for_wer": len(deltas),
            "wer_delta_mean_points": sum(deltas) / len(deltas) if deltas else None,
            "wer_delta_worst_points": max(deltas) if deltas else None,
            "wer_delta_best_points": min(deltas) if deltas else None,
            "dropouts_total": sum(row["artifacts"]["dropouts"] for row in rows),
            "discontinuities_total": sum(row["artifacts"]["discontinuities"] for row in rows),
            "clipped_samples_total": 0,
            "length_mismatches": 0,
            "rtf_median": 0.02,
            "rtf_p95": 0.03,
            "audio_minutes": 0.33,
        },
    }


def test_report_states_the_configuration_it_came_from() -> None:
    text = render(payload([row("lec-en-01", "lecture-music")]))
    assert "**passthrough** v1" in text
    assert "faster-whisper:small:int8" in text
    assert "abc1234" in text
    assert "20261206T120000Z" in text


def test_perfect_run_reports_zero_delta_respectfully() -> None:
    text = render(payload([row("lec-en-01", "lecture-music"), row("mus-nn-01", "music-only", delta=None, level=-30.0)]))
    assert "WER delta: **+0.00 points**" in text
    assert "Every selected clip has a WER delta" not in text  # music-only has no transcript
    assert "no reference transcript" not in text  # absent WER blocks are not "errors"


def test_missing_wer_is_reported_as_missing_not_as_zero() -> None:
    rows = [row("lec-en-01", "lecture-music", delta=None)]
    rows[0]["wer"] = {"wer_error": "no reference transcript for this clip"}
    text = render(payload(rows, wer=False))
    assert "not measured" in text
    assert "no reference transcript for this clip" in text
    assert "These clips are *missing* from the WER averages above; they are not zeroes." in text


def test_negative_level_change_is_shown_with_its_sign() -> None:
    text = render(payload([row("mus-nn-01", "music-only", level=-26.5, delta=None)]))
    assert "-26.50" in text


def test_length_mismatch_is_visible() -> None:
    broken = row("lec-en-01", "lecture-music")
    broken["length_equal"] = False
    text = render(payload([broken]))
    assert "LENGTH" in text


def test_report_is_deterministic() -> None:
    data = payload([row("lec-en-01", "lecture-music")])
    assert render(data) == render(data)


def test_reproduction_command_matches_the_run() -> None:
    text = render(payload([row("lec-en-01", "lecture-music")]))
    assert "python -m eval.harness --manifest eval/manifest.json --pipeline passthrough --model small" in text
