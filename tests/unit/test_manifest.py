"""Manifest rules (T1 step 1.1): each defect is rejected, and the good file passes.

Every bad case asserts the *field* that is named in the message, so a user fixing a manifest
is told where the problem is instead of "invalid manifest".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval import validate_manifest as cli
from eval.schema import (
    CATEGORY_LIST,
    CATEGORIES,
    NO_LANGUAGE,
    load_manifest,
    validate_manifest,
)

SHA = "a" * 64


def clip(**overrides: Any) -> dict[str, Any]:
    """A minimal valid clip: speech over music, English."""
    base: dict[str, Any] = {
        "id": "lec-en-01",
        "path": "eval/data/mixes/lec-en-01.wav",
        "category": "lecture-music",
        "language": "en",
        "duration_s": 24.0,
        "sample_rate": 48_000,
        "channels": 1,
        "source_url": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
        "source_ids": ["librispeech:1272-128104-0000"],
        "license": "CC BY 4.0",
        "checksum_sha256": SHA,
        "transcript": "mister quilter is the apostle of the middle classes",
        "music_type": "bed-drums-bass",
        "snr_db": 0.0,
        "speakers": 1,
        "recipe": {"generator": "eval.mix", "seed": 1103},
        "notes": "",
    }
    base.update(overrides)
    for key, value in overrides.items():
        if value is None:
            base.pop(key, None)
    return base


def manifest(*clips: dict[str, Any], version: int = 1) -> dict[str, Any]:
    return {"version": version, "generated_by": "tests", "clips": list(clips)}


def full_manifest() -> dict[str, Any]:
    """A manifest that meets every target, for the coverage tests."""
    clips: list[dict[str, Any]] = []
    for category in CATEGORY_LIST:
        if category.target is None:
            continue  # variable-size category (user-recorded), not part of the matrix
        for index in range(1, category.target + 1):
            spec = CATEGORIES[category.name]
            speech = spec.has_speech
            language = ("en", "ar")[(index - 1) % 2] if speech else NO_LANGUAGE
            token = "nn" if language == NO_LANGUAGE else language
            entry: dict[str, Any] = {
                "id": f"{category.prefix}-{token}-{index:02d}",
                "path": f"eval/data/mixes/{category.prefix}-{token}-{index:02d}.wav",
                "category": category.name,
                "language": language,
                "duration_s": 20.0 + index,
                "sample_rate": 48_000,
                "channels": 1,
                "source_url": "https://example.org/source",
                "license": "CC BY 4.0",
                "checksum_sha256": SHA,
                "speakers": (2 if category.name == "conversation" else 1) if speech else 0,
            }
            if speech:
                entry["transcript"] = "a reference transcript"
            if spec.has_music:
                entry["music_type"] = "bed-drums-bass"
            if category.name in ("lecture-music", "news-bed", "spoken-instruments", "conversation"):
                entry["snr_db"] = 0.0
            clips.append(entry)
    return manifest(*clips)


def errors_of(data: Any, **kwargs: Any) -> list[str]:
    return [str(issue) for issue in validate_manifest(data, **kwargs).errors]


# -- the good path -----------------------------------------------------------


def test_valid_clip_passes() -> None:
    result = validate_manifest(manifest(clip()))
    assert result.ok, result.errors
    assert len(result.clips) == 1
    assert result.clips[0].id == "lec-en-01"
    assert result.clips[0].is_mixed


def test_partial_set_warns_about_gaps() -> None:
    result = validate_manifest(manifest(clip()))
    assert any("target is 8" in str(warning) for warning in result.warnings)


def test_full_manifest_passes_strict() -> None:
    data = full_manifest()
    result = validate_manifest(data, strict=True)
    assert result.ok, result.errors
    fixed = [category.target for category in CATEGORY_LIST if category.target is not None]
    assert result.stats.total == sum(fixed) == 50
    assert result.stats.gaps() == {}
    assert result.stats.languages["en"] > 0 and result.stats.languages["ar"] > 0


def test_partial_set_fails_strict() -> None:
    result = validate_manifest(manifest(clip()), strict=True)
    assert not result.ok
    assert any("target is 8" in str(error) for error in result.errors)


def test_missing_language_fails_strict() -> None:
    data = full_manifest()
    # Drop Arabic entirely: re-label those clips 'en' with unused two-digit indices so the
    # ids stay unique and the only complaint left is the missing language.
    for entry in data["clips"]:
        prefix, token, number = entry["id"].split("-")
        if token != "ar":
            continue
        new_id = f"{prefix}-en-{int(number) + 40:02d}"
        entry["id"] = new_id
        entry["path"] = f"eval/data/mixes/{new_id}.wav"
        entry["language"] = "en"
    result = validate_manifest(data, strict=True)
    assert not result.ok, result.errors
    assert any("no 'ar' clips" in str(error) for error in result.errors)


def test_matrix_formatting_names_missing_categories() -> None:
    from eval.schema import format_matrix

    text = format_matrix(validate_manifest(manifest(clip())).stats)
    assert "lecture-music" in text and "count  target" in text
    assert "MISSING" in text
    assert "total: 1 clips" in text


# -- per-clip defects --------------------------------------------------------


def test_duplicate_id_rejected() -> None:
    messages = errors_of(manifest(clip(), clip()))
    assert any("duplicate of clips[0]" in message for message in messages)


def test_missing_field_names_the_field() -> None:
    messages = errors_of(manifest(clip(license=None)))
    assert any("license" in message and "required" in message for message in messages)


def test_empty_license_rejected() -> None:
    messages = errors_of(manifest(clip(license="  ")))
    assert any("license" in message and "must name" in message for message in messages)


@pytest.mark.parametrize("duration", [9.9, 60.1, 0, -5])
def test_duration_out_of_range_rejected(duration: float) -> None:
    messages = errors_of(manifest(clip(duration_s=duration)))
    assert any("duration_s" in message for message in messages)


def test_duration_must_be_number() -> None:
    messages = errors_of(manifest(clip(duration_s="24")))
    assert any("duration_s" in message and "number" in message for message in messages)


def test_unknown_category_rejected() -> None:
    messages = errors_of(manifest(clip(category="podcast")))
    assert any("unknown category" in message for message in messages)


def test_transcript_on_music_only_clip_rejected() -> None:
    music = clip(
        id="mus-nn-01",
        category="music-only",
        language=NO_LANGUAGE,
        transcript="should not be here",
        speakers=0,
    )
    messages = errors_of(manifest(music))
    assert any("transcript" in message and "no speech" in message for message in messages)


def test_missing_transcript_on_speech_rejected() -> None:
    messages = errors_of(manifest(clip(transcript=None)))
    assert any("transcript" in message and "reference transcript" in message for message in messages)


def test_bad_checksum_rejected() -> None:
    messages = errors_of(manifest(clip(checksum_sha256="abc123")))
    assert any("checksum_sha256" in message for message in messages)


def test_path_outside_data_dir_rejected() -> None:
    messages = errors_of(manifest(clip(path="audio/somewhere.wav")))
    assert any("path" in message and "eval/data" in message for message in messages)


def test_path_traversal_rejected() -> None:
    messages = errors_of(manifest(clip(path="eval/data/../../etc/passwd.wav")))
    assert any("path" in message and "relative" in message for message in messages)


def test_id_prefix_mismatch_rejected() -> None:
    messages = errors_of(manifest(clip(id="mus-en-01")))
    assert any("prefix" in message and "lecture-music" in message for message in messages)


def test_id_language_mismatch_rejected() -> None:
    messages = errors_of(manifest(clip(id="lec-ar-01")))
    assert any("language part" in message for message in messages)


def test_id_pattern_rejected() -> None:
    messages = errors_of(manifest(clip(id="lecture-1")))
    assert any("must look like" in message for message in messages)


def test_missing_snr_on_mixed_clip_rejected() -> None:
    messages = errors_of(manifest(clip(snr_db=None)))
    assert any("snr_db" in message and "SNR" in message for message in messages)


def test_snr_on_non_mixed_clip_rejected() -> None:
    speech = clip(id="spch-en-01", category="speech-only", music_type=None, snr_db=3.0)
    messages = errors_of(manifest(speech))
    assert any("snr_db" in message and "not a mix" in message for message in messages)


def test_missing_music_type_rejected() -> None:
    messages = errors_of(manifest(clip(music_type=None)))
    assert any("music_type" in message for message in messages)


@pytest.mark.parametrize("sample_rate", [22_050, 8_000, "48000"])
def test_bad_sample_rate_rejected(sample_rate: object) -> None:
    messages = errors_of(manifest(clip(sample_rate=sample_rate)))
    assert any("sample_rate" in message for message in messages)


@pytest.mark.parametrize("channels", [6, 0, 1.5])
def test_bad_channels_rejected(channels: object) -> None:
    messages = errors_of(manifest(clip(channels=channels)))
    assert any("channels" in message for message in messages)


def test_language_none_on_speech_rejected() -> None:
    messages = errors_of(manifest(clip(language=NO_LANGUAGE, id="lec-nn-01")))
    assert any("language" in message and "cannot be 'none'" in message for message in messages)


def test_language_required_on_silent_clip() -> None:
    silence = clip(
        id="sil-en-01",
        category="silence",
        transcript=None,
        music_type=None,
        snr_db=None,
        speakers=0,
    )
    messages = errors_of(manifest(silence))
    assert any("language" in message and "no speech" in message for message in messages)


def test_conversation_needs_two_speakers() -> None:
    conversation = clip(id="conv-en-01", category="conversation", speakers=1)
    messages = errors_of(manifest(conversation))
    assert any("speakers" in message and "two speakers" in message for message in messages)


def test_music_only_needs_zero_speakers() -> None:
    music = clip(
        id="mus-nn-01",
        category="music-only",
        language=NO_LANGUAGE,
        transcript=None,
        snr_db=None,
        speakers=1,
    )
    messages = errors_of(manifest(music))
    assert any("speakers" in message and "expected 0" in message for message in messages)


# -- document-level defects --------------------------------------------------


def test_top_level_must_be_object() -> None:
    assert any("top level" in message for message in errors_of([clip()]))


def test_clips_must_be_list() -> None:
    assert any("clips" in message and "list" in message for message in errors_of({"version": 1, "clips": {}}))


def test_empty_dataset_rejected() -> None:
    assert any("empty" in message for message in errors_of(manifest()))


def test_wrong_version_rejected() -> None:
    assert any("version 1" in message for message in errors_of(manifest(clip(), version=2)))


def test_clip_entry_must_be_object() -> None:
    assert any("expected an object" in message for message in errors_of(manifest("lec-en-01")))


# -- file and CLI ------------------------------------------------------------


def test_load_missing_file(tmp_path: Path) -> None:
    result = load_manifest(tmp_path / "nope.json")
    assert not result.ok
    assert "no such file" in str(result.errors[0])


def test_load_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    result = load_manifest(path)
    assert not result.ok
    assert "invalid JSON" in str(result.errors[0])


def test_cli_accepts_partial_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest(clip())), encoding="utf-8")
    assert cli.main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "ok: 1 clips" in captured.out


def test_cli_strict_rejects_partial(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest(clip())), encoding="utf-8")
    assert cli.main([str(path), "--strict"]) == 1
    captured = capsys.readouterr()
    assert "error(s) in" in captured.err


def test_cli_stats_prints_matrix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest(clip())), encoding="utf-8")
    assert cli.main([str(path), "--stats"]) == 0
    out = capsys.readouterr().out
    assert "MISSING" in out and "total: 1 clips" in out


def test_cli_reports_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([str(tmp_path / "absent.json"), "--quiet"]) == 1
    assert "no such file" in capsys.readouterr().err
