"""T3 step 3.6: the benchmark's aggregation and report, on fabricated results.

The audio never enters here: `render` reads payloads, so a payload is the whole input. That makes
it cheap to pin the rules that decide what the report says — music-only dropouts are not speech
damage, the ranking uses the worse language, an unscored clip is a dash — without running a model.
"""

from __future__ import annotations

from pathlib import Path

from eval import model_benchmark


def _row(
    clip_id: str,
    category: str,
    *,
    language: str = "none",
    level_change_db: float = 0.0,
    dropouts: int = 0,
    discontinuities: int = 0,
    wer: float | None = None,
    rtf: float = 0.5,
) -> dict:
    artifacts = {
        "clipping_ratio": 0.0,
        "clipped_samples": 0,
        "peak": 0.5,
        "dc_offset": 0.0,
        "dropouts": dropouts,
        "longest_dropout_s": 0.1 if dropouts else 0.0,
        "discontinuities": discontinuities,
    }
    row = {
        "id": clip_id,
        "category": category,
        "language": language,
        "duration_s": 30.0,
        "sample_rate": 48_000,
        "samples_in": 1_440_000,
        "samples_out": 1_440_000,
        "length_equal": True,
        "level_change_db": level_change_db,
        "rtf": rtf,
        "elapsed_s": 15.0,
        "artifacts": artifacts,
    }
    if wer is not None:
        row["wer"] = {"wer_delta_points": wer}
    return row


def _payload(candidate: str, rows: list[dict], *, chunk_ms: float = 480.0, weights_mb: float = 10.0) -> dict:
    return {
        "run_id": f"run-{candidate}",
        "clips_requested": [row["id"] for row in rows],
        "config": {"asr": "faster-whisper:small:int8"},
        "clips": rows,
        "chunk_ms": chunk_ms,
        "peak_rss_mb": 1000,
        "summary": {
            "clips": len(rows),
            "audio_minutes": sum(row["duration_s"] for row in rows) / 60.0,
            "dropouts_total": sum(row["artifacts"]["dropouts"] for row in rows),
            "discontinuities_total": sum(row["artifacts"]["discontinuities"] for row in rows),
            "length_mismatches": 0,
            "rtf_median": 0.5,
        },
        "model": {
            "id": candidate,
            "name": f"{candidate} family",
            "license": {"verdict": "research-only"},
            "weights_files": [{"bytes": int(weights_mb * 1e6)}],
        },
    }


ROWS = [
    _row("mus-nn-01", "music-only", level_change_db=-40.0, dropouts=30),
    _row("spch-en-01", "speech-only", language="en", level_change_db=-0.1, wer=0.5),
    _row("lec-en-01", "lecture-music", language="en", level_change_db=-0.4, dropouts=4, wer=2.0),
    _row("lec-ar-01", "lecture-music", language="ar", level_change_db=-0.4, wer=-6.0),
]


def test_music_only_dropouts_are_not_counted_as_speech_damage() -> None:
    summary = model_benchmark.candidate_summary(_payload("htdemucs", ROWS))
    assert summary["dropouts"] == 34  # everything, for the record
    assert summary["speech_dropouts"] == 4  # only the hole in somebody talking
    assert summary["music_attenuation_db"] == 40.0
    assert summary["speech_preservation_db"] == -0.1


def test_ranking_uses_the_worse_language_never_the_pooled_mean() -> None:
    good_both = _payload(
        "good-both",
        [
            _row("mus-nn-01", "music-only", level_change_db=-30.0),
            _row("lec-en-01", "lecture-music", language="en", wer=-2.0),
            _row("lec-ar-01", "lecture-music", language="ar", wer=-2.0),
        ],
    )
    lopsided = _payload(
        "lopsided",
        [
            _row("mus-nn-01", "music-only", level_change_db=-30.0),
            _row("lec-en-01", "lecture-music", language="en", wer=-9.0),
            _row("lec-ar-01", "lecture-music", language="ar", wer=+6.0),
        ],
    )
    ranked = model_benchmark.rank_candidates(
        [model_benchmark.candidate_summary(payload) for payload in (lopsided, good_both)]
    )
    assert [summary["id"] for summary in ranked] == ["good-both", "lopsided"]


def test_a_candidate_that_removes_nothing_ranks_last_however_clean_its_wer() -> None:
    do_nothing = _payload(
        "dsp-baseline",
        [
            _row("mus-nn-01", "music-only", level_change_db=-0.2),
            _row("lec-en-01", "lecture-music", language="en", wer=0.0),
        ],
    )
    separator = _payload(
        "mdx-extra",
        [
            _row("mus-nn-01", "music-only", level_change_db=-40.0),
            _row("lec-en-01", "lecture-music", language="en", wer=+3.0),
        ],
    )
    ranked = model_benchmark.rank_candidates(
        [model_benchmark.candidate_summary(payload) for payload in (do_nothing, separator)]
    )
    assert [summary["id"] for summary in ranked] == ["mdx-extra", "dsp-baseline"]


def test_render_is_deterministic_and_marks_unscored_clips(tmp_path: Path) -> None:
    payloads = [_payload("htdemucs", ROWS, chunk_ms=7_800.0), _payload("dsp-baseline", ROWS)]
    first = tmp_path / "a.md"
    second = tmp_path / "b.md"
    model_benchmark.render(payloads, report_path=first)
    model_benchmark.render(payloads, report_path=second)
    text = first.read_text(encoding="utf-8")
    assert text == second.read_text(encoding="utf-8")
    assert "| `mus-nn-01` | music-only | — | — |" in text
    assert "ranks first" in text
    assert "Research-only weights" in text


def test_collect_refuses_to_invent_a_missing_candidate(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(SystemExit, match="no results"):
        model_benchmark.collect(tmp_path, ["htdemucs"])
