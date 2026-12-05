"""Tests for the `eval/local/` intake (D-022).

The intake is the only path by which committed audio enters the evaluation set, so these tests
check both directions: a good clip becomes a schema-valid manifest entry with the right
provenance, and a bad upload is rejected with a message that says what to fix. Files are tiny
generated WAVs — nothing is downloaded and nothing is listened to.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path
from typing import Any

import pytest

from eval.local import MAX_CLIP_BYTES, format_table, load_local, main
from eval.schema import LOCAL_ROOT, USER_CATEGORY, validate_manifest


def write_wav(path: Path, seconds: float = 12.0, sample_rate: int = 16_000, channels: int = 1) -> Path:
    """A silent but perfectly valid WAV of the requested shape."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * int(seconds * sample_rate) * channels)
    return path


def write_index(root: Path, *clips: dict[str, Any]) -> Path:
    index = root / "index.json"
    index.write_text(json.dumps({"version": 1, "clips": list(clips)}), encoding="utf-8")
    return index


def entry(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "file": "take-01.wav",
        "language": "ar",
        "license": "Recorded by me on 2026-12-06; released under CC BY 4.0.",
        "speakers": 1,
        "content": "nasheed",
    }
    base.update(overrides)
    return base


def check(root: Path) -> Any:
    return load_local(root / "index.json", root=root)


# -- the good path -----------------------------------------------------------


def test_empty_index_is_valid(tmp_path: Path) -> None:
    write_index(tmp_path)
    result = check(tmp_path)
    assert result.ok, result.errors
    assert result.clips == []
    assert "no user-provided clips" in format_table(result)


def test_valid_clip_becomes_a_manifest_entry(tmp_path: Path) -> None:
    audio = write_wav(tmp_path / "take-01.wav")
    write_index(tmp_path, entry())

    result = check(tmp_path)
    assert result.ok, result.errors
    clip = result.clips[0]
    manifest_entry = clip.entry

    assert manifest_entry["id"] == "usr-ar-01"
    assert manifest_entry["category"] == USER_CATEGORY
    assert manifest_entry["path"] == f"{LOCAL_ROOT}/take-01.wav"
    assert manifest_entry["source_url"] == "user-provided"
    assert manifest_entry["source_ids"] == ["local:take-01.wav"]
    assert manifest_entry["license"].startswith("Recorded by me")
    assert manifest_entry["duration_s"] == pytest.approx(12.0, abs=0.05)
    assert manifest_entry["sample_rate"] == 16_000
    assert manifest_entry["channels"] == 1
    assert manifest_entry["checksum_sha256"] == hashlib.sha256(audio.read_bytes()).hexdigest()
    assert manifest_entry["recipe"]["content"] == "nasheed"

    # The rendered manifest must pass the same validator everything downstream trusts.
    rendered = validate_manifest({"version": 1, "clips": [manifest_entry]})
    assert rendered.errors == []
    assert rendered.clips[0].id == "usr-ar-01"


def test_ids_are_numbered_in_index_order(tmp_path: Path) -> None:
    write_wav(tmp_path / "b.wav")
    write_wav(tmp_path / "a.wav")
    write_index(tmp_path, entry(file="b.wav"), entry(file="a.wav"))

    result = check(tmp_path)
    assert result.ok, result.errors
    assert [clip.entry["id"] for clip in result.clips] == ["usr-ar-01", "usr-ar-02"]


def test_stereo_clip_is_accepted(tmp_path: Path) -> None:
    write_wav(tmp_path / "take-01.wav", channels=2)
    write_index(tmp_path, entry())
    result = check(tmp_path)
    assert result.ok, result.errors
    assert result.clips[0].entry["channels"] == 2


def test_a_declared_category_is_kept(tmp_path: Path) -> None:
    write_wav(tmp_path / "clean.wav")
    write_index(
        tmp_path,
        entry(file="clean.wav", category="speech-only", transcript="marhaban bikum", content=None),
    )
    result = check(tmp_path)
    assert result.ok, result.errors
    assert result.clips[0].entry["id"] == "spch-ar-01"
    assert result.clips[0].entry["category"] == "speech-only"


def test_emit_writes_a_manifest_fragment(tmp_path: Path) -> None:
    write_wav(tmp_path / "take-01.wav")
    index = write_index(tmp_path, entry())
    out = tmp_path / "fragment.json"

    assert main(["--index", str(index), "--emit", str(out), "--quiet"]) == 0
    fragment = json.loads(out.read_text(encoding="utf-8"))
    assert fragment["version"] == 1
    assert [clip["id"] for clip in fragment["clips"]] == ["usr-ar-01"]


# -- rejections --------------------------------------------------------------


def test_missing_file_is_named(tmp_path: Path) -> None:
    write_index(tmp_path, entry(file="nope.wav"))
    result = check(tmp_path)
    assert not result.ok
    assert any("nope.wav" in str(issue) and "does not exist" in str(issue) for issue in result.errors)


def test_too_short_clip_is_rejected(tmp_path: Path) -> None:
    write_wav(tmp_path / "take-01.wav", seconds=3.0)
    write_index(tmp_path, entry())
    result = check(tmp_path)
    assert not result.ok
    assert any("outside 10-60 s" in str(issue) for issue in result.errors)


def test_unsupported_sample_rate_gets_a_convert_command(tmp_path: Path) -> None:
    write_wav(tmp_path / "take-01.wav", sample_rate=8000)
    write_index(tmp_path, entry())
    result = check(tmp_path)
    assert not result.ok
    assert any("8000 Hz" in str(issue) and "-ar 48000" in str(issue) for issue in result.errors)


def test_missing_licence_is_rejected(tmp_path: Path) -> None:
    write_wav(tmp_path / "take-01.wav")
    write_index(tmp_path, entry(license=""))
    result = check(tmp_path)
    assert not result.ok
    assert any("license" in str(issue) for issue in result.errors)


def test_unconvertable_container_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "take-01.m4a").write_bytes(b"not audio")
    write_index(tmp_path, entry(file="take-01.m4a"))
    result = check(tmp_path)
    assert not result.ok
    assert any(".wav, .flac" in str(issue) for issue in result.errors)


def test_path_traversal_is_rejected(tmp_path: Path) -> None:
    outside = write_wav(tmp_path.parent / "outside.wav")
    write_index(tmp_path, entry(file=f"../{outside.name}"))
    result = check(tmp_path)
    assert not result.ok
    assert any("no '..'" in str(issue) for issue in result.errors)


def test_duplicate_file_is_rejected(tmp_path: Path) -> None:
    write_wav(tmp_path / "take-01.wav")
    write_index(tmp_path, entry(), entry())
    result = check(tmp_path)
    assert not result.ok
    assert any("duplicate of clips[0]" in str(issue) for issue in result.errors)


def test_oversize_clip_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_wav(tmp_path / "take-01.wav")
    write_index(tmp_path, entry())
    monkeypatch.setattr("eval.local.MAX_CLIP_BYTES", 1024)
    result = check(tmp_path)
    assert not result.ok
    assert any("per-clip limit" in str(issue) for issue in result.errors)
    assert MAX_CLIP_BYTES > 1024  # the real limit is the generous one


def test_speech_category_needs_a_transcript(tmp_path: Path) -> None:
    write_wav(tmp_path / "clean.wav")
    write_index(tmp_path, entry(file="clean.wav", category="speech-only"))
    result = check(tmp_path)
    assert not result.ok
    assert any("transcript" in str(issue) for issue in result.errors)


def test_missing_index_is_reported(tmp_path: Path) -> None:
    result = load_local(tmp_path / "index.json", root=tmp_path)
    assert not result.ok
    assert any("no index.json" in str(issue) for issue in result.errors)


def test_wrong_index_version_is_reported(tmp_path: Path) -> None:
    (tmp_path / "index.json").write_text(json.dumps({"version": 99, "clips": []}), encoding="utf-8")
    result = check(tmp_path)
    assert not result.ok
    assert any("expected index version 1" in str(issue) for issue in result.errors)


# -- schema rule: only eval/local/ holds committed audio ---------------------


def test_user_clip_path_must_be_under_eval_local() -> None:
    entry_dict = {
        "id": "usr-ar-01",
        "path": "eval/data/mixes/usr-ar-01.wav",
        "recipe": {"generator": "user-provided"},
        "category": USER_CATEGORY,
        "language": "ar",
        "duration_s": 20.0,
        "sample_rate": 48_000,
        "channels": 1,
        "source_url": "user-provided",
        "license": "CC BY 4.0",
        "checksum_sha256": "0" * 64,
        "speakers": 1,
    }
    result = validate_manifest({"version": 1, "clips": [entry_dict]})
    assert any("user-provided clip must live under 'eval/local/'" in str(issue) for issue in result.errors)
