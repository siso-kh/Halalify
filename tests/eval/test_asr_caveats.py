"""A caveat has to come from the clip's recipe, not from a hand-written list of ids."""

from __future__ import annotations

from typing import Any

from eval import asr_benchmark
from eval.asr_benchmark import clip_caveats


def clip(*, category: str = "speech-only", recipe: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": f"{category}-01",
        "category": category,
        "language": "en",
        "recipe": recipe or {},
    }


def test_clean_speech_carries_no_caveat() -> None:
    assert clip_caveats(clip()) == []


def test_overlapping_speakers_are_flagged() -> None:
    caveats = clip_caveats(clip(category="conversation", recipe={"overlap": True, "snr_db": 0.0}))
    assert any("overlap" in caveat for caveat in caveats)


def test_zero_or_negative_snr_music_is_flagged_with_the_level() -> None:
    caveats = clip_caveats(clip(category="spoken-instruments", recipe={"snr_db": 0.0}))
    assert any("+0 dB SNR" in caveat for caveat in caveats)
    assert any("-5 dB SNR" in caveat for caveat in clip_caveats(clip(recipe={"snr_db": -5.0})))


def test_a_quiet_bed_is_not_flagged() -> None:
    assert clip_caveats(clip(category="news-bed", recipe={"snr_db": 10.0})) == []


def result(name: str, *, caveats: dict[str, list[str]]) -> dict[str, Any]:
    rows = []
    for clip_id, wer in (("conv-en-01", 0.472), ("spch-en-01", 0.06)):
        row: dict[str, Any] = {
            "id": clip_id,
            "category": "conversation" if clip_id.startswith("conv") else "speech-only",
            "language": "en",
            "duration_s": 30.0,
            "text": "",
            "load_s": 0.0,
            "transcribe_s": 1.0,
            "rtf": 0.1,
            "wer": wer,
            "substitutions": 1,
            "deletions": 1,
            "insertions": 1,
            "reference_words": 120,
        }
        if clip_id in caveats:
            row["caveats"] = caveats[clip_id]
        rows.append(row)
    return {
        "backend": {
            "id": name,
            "runtime": f"{name} runtime",
            "licence": "MIT",
            "languages": ["en", "ar"],
            "size_bytes": {"en": 1, "ar": 1},
            "note": "",
        },
        "peak_rss_mb": 100.0,
        "clips": rows,
        "summary": {
            "wer_en": 0.2,
            "wer_ar": None,
            "wer_all": 0.2,
            "rtf_median": 0.1,
            "load_s": 0.0,
            "scored_clips": 2,
            "unscored_clips": 0,
        },
    }


def test_report_explains_which_absolute_wers_belong_to_the_clip() -> None:
    text = asr_benchmark.render_report([result("alpha", caveats={"conv-en-01": ["two speakers overlap"]})])
    assert "belongs to the clip" in text
    assert "conv-en-01" in text
    assert "two speakers overlap" in text
    # A clip without caveats must not be listed in that section.
    section = text.split("belongs to the clip", 1)[1]
    assert "spch-en-01" not in section


def test_report_omits_the_section_when_no_clip_needs_one() -> None:
    text = asr_benchmark.render_report([result("alpha", caveats={})])
    assert "belongs to the clip" not in text
