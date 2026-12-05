"""T1 step 1.6: the manifest is read back from the audio, not trusted from the indexes.

The builder's job is to be unimpressed by its inputs: a duration in an index, a missing file, a
transcript that is all diacritics — each has to be caught here, because everything downstream
trusts this file.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval.build_manifest import GENERATED_LICENSE, GENERATED_URL, build, write_manifest
from eval.schema import load_manifest


def write_wav(path: Path, *, seconds: float = 10.0, sample_rate: int = 16_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(round(seconds * sample_rate))
    samples = (0.2 * np.sin(2 * np.pi * 440.0 * np.arange(count) / sample_rate)).astype(np.float32)
    pcm = np.round(samples * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


def mix_entry(
    clip_id: str,
    category: str,
    language: str,
    *,
    speakers: int = 1,
    duration_s: float = 99.0,
    **extra: Any,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": clip_id,
        "path": f"eval/data/mixes/{clip_id}.wav",
        "category": category,
        "language": language,
        "duration_s": duration_s,
        "sample_rate": 48_000,
        "channels": 1,
        "speakers": speakers,
        "source_ids": ["librispeech:1272-128104-0000"],
        "recipe": {"generator": "eval.mix", "kind": "mix", "seed": 1},
    }
    entry.update(extra)
    return entry


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    entries = [
        mix_entry(
            "lec-en-01",
            "lecture-music",
            "en",
            transcript="mister quilter is the apostle of the middle classes",
            music_type="pad-chords",
            snr_db=0.0,
        ),
        mix_entry("mus-nn-01", "music-only", "none", speakers=0, music_type="pad-chords"),
        mix_entry("sil-nn-01", "silence", "none", speakers=0, notes="digitally silent clip"),
    ]
    for entry in entries:
        write_wav(root / "mixes" / f"{entry['id']}.wav")
    (root / "mixes").mkdir(parents=True, exist_ok=True)
    (root / "mixes" / "index.json").write_text(
        json.dumps({"version": 1, "clips": entries}), encoding="utf-8"
    )
    # A valid but empty local index, so a missing one never masks the behaviour under test.
    (tmp_path / "local-index-empty.json").write_text(
        json.dumps({"version": 1, "clips": []}), encoding="utf-8"
    )
    return root


def empty_local(data_dir: Path) -> Path:
    return data_dir.parent / "local-index-empty.json"


@pytest.fixture
def local_index(tmp_path: Path) -> Path:
    folder = tmp_path / "local"
    write_wav(folder / "take-01.wav", seconds=12.0, sample_rate=44_100)
    index = {
        "version": 1,
        "clips": [
            {
                "file": "take-01.wav",
                "category": "user-recorded",
                "language": "ar",
                "license": "Recorded by the author; CC BY 4.0.",
                "speakers": 1,
            }
        ],
    }
    path = folder / "index.json"
    path.write_text(json.dumps(index), encoding="utf-8")
    return path


def by_id(payload: dict[str, Any], clip_id: str) -> dict[str, Any]:
    return next(clip for clip in payload["clips"] if clip["id"] == clip_id)


# -- what the files decide ---------------------------------------------------


def test_duration_and_format_come_from_the_audio(data_dir: Path) -> None:
    payload, _, problems = build(data_dir, local_index=empty_local(data_dir))
    assert problems == []
    clip = by_id(payload, "lec-en-01")
    # The index claimed 99 s at 48 kHz; the file is 10 s at 16 kHz and the file wins.
    assert clip["duration_s"] == 10.0
    assert clip["sample_rate"] == 16_000
    assert clip["channels"] == 1


def test_checksum_is_the_file_hash(data_dir: Path) -> None:
    payload, _, _ = build(data_dir, local_index=empty_local(data_dir))
    clip = by_id(payload, "lec-en-01")
    path = data_dir / "mixes" / "lec-en-01.wav"
    assert clip["checksum_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_provenance_names_the_corpus_and_notes_the_generated_music(data_dir: Path) -> None:
    payload, _, _ = build(data_dir, local_index=empty_local(data_dir))
    lecture = by_id(payload, "lec-en-01")
    assert lecture["source_url"] == "https://www.openslr.org/resources/12/dev-clean.tar.gz"
    assert "CC BY 4.0" in lecture["license"] and "generated music" in lecture["license"]
    # A bare bed has no upstream at all; claiming a corpus URL for it would be a false claim.
    music = by_id(payload, "mus-nn-01")
    assert music["source_url"] == GENERATED_URL
    assert music["license"] == GENERATED_LICENSE


def test_arabic_speech_uses_the_arabic_corpus(data_dir: Path) -> None:
    entries = json.loads((data_dir / "mixes" / "index.json").read_text())
    entries["clips"].append(
        mix_entry(
            "phone-ar-01",
            "phone-noisy",
            "ar",
            transcript="مرحبا بالعالم",
            recipe={"generator": "eval.mix", "kind": "phone"},
        )
    )
    write_wav(data_dir / "mixes" / "phone-ar-01.wav")
    (data_dir / "mixes" / "index.json").write_text(json.dumps(entries), encoding="utf-8")
    payload, _, problems = build(data_dir, local_index=empty_local(data_dir))
    assert problems == []
    clip = by_id(payload, "phone-ar-01")
    assert "MBZUAI/ClArTTS" in clip["source_url"]
    assert clip["license"] == "CC BY 4.0"  # no music in a phone clip, so no extra note


# -- what the builder refuses ------------------------------------------------


def test_missing_audio_is_reported_and_named(data_dir: Path) -> None:
    (data_dir / "mixes" / "mus-nn-01.wav").unlink()
    payload, _, problems = build(data_dir, local_index=empty_local(data_dir))
    assert any("mus-nn-01" in problem and "does not exist" in problem for problem in problems)
    assert "mus-nn-01" not in [clip["id"] for clip in payload["clips"]]


def test_transcript_that_normalises_to_nothing_is_rejected(data_dir: Path) -> None:
    entries = json.loads((data_dir / "mixes" / "index.json").read_text())
    entries["clips"][0]["transcript"] = "\u064b\u0651 ..."
    (data_dir / "mixes" / "index.json").write_text(json.dumps(entries), encoding="utf-8")
    payload, _, problems = build(data_dir, local_index=empty_local(data_dir))
    assert any("normalises to nothing" in problem for problem in problems)
    assert "lec-en-01" not in [clip["id"] for clip in payload["clips"]]


def test_duplicate_ids_are_reported(data_dir: Path) -> None:
    entries = json.loads((data_dir / "mixes" / "index.json").read_text())
    entries["clips"].append(mix_entry("mus-nn-01", "music-only", "none", speakers=0))
    (data_dir / "mixes" / "index.json").write_text(json.dumps(entries), encoding="utf-8")
    _, _, problems = build(data_dir, local_index=empty_local(data_dir))
    assert any("duplicate id" in problem for problem in problems)


# -- the eval/local fragment -------------------------------------------------


def test_local_clip_is_merged_with_its_own_provenance(data_dir: Path, local_index: Path) -> None:
    payload, result, problems = build(data_dir, local_index=local_index)
    assert problems == []
    user = by_id(payload, "usr-ar-01")
    assert user["source_url"] == "user-provided"
    assert user["license"].startswith("Recorded by the author")
    assert user["duration_s"] == 12.0
    assert user["sample_rate"] == 44_100
    assert result.stats.counts["user-recorded"] == 1


def test_empty_local_index_contributes_nothing(data_dir: Path, tmp_path: Path) -> None:
    index = tmp_path / "empty.json"
    index.write_text(json.dumps({"version": 1, "clips": []}), encoding="utf-8")
    payload, _, problems = build(data_dir, local_index=index)
    assert problems == []
    assert all(not clip["id"].startswith("usr-") for clip in payload["clips"])


# -- ordering, validation and rebuilds ---------------------------------------


def test_clips_are_ordered_by_category_then_id(data_dir: Path) -> None:
    payload, _, _ = build(data_dir, local_index=empty_local(data_dir))
    ids = [clip["id"] for clip in payload["clips"]]
    assert ids == ["lec-en-01", "mus-nn-01", "sil-nn-01"]


def test_partial_set_is_a_warning_until_strict(data_dir: Path) -> None:
    _, relaxed, _ = build(data_dir, local_index=empty_local(data_dir))
    _, strict, _ = build(data_dir, local_index=empty_local(data_dir), strict=True)
    assert relaxed.ok and not relaxed.errors
    assert any("target is 8" in str(warning) for warning in relaxed.warnings)
    assert not strict.ok


def test_rebuild_is_byte_identical(data_dir: Path, tmp_path: Path) -> None:
    first = tmp_path / "one.json"
    second = tmp_path / "two.json"
    for target in (first, second):
        payload, _, problems = build(data_dir, local_index=empty_local(data_dir))
        assert problems == []
        write_manifest(payload, target)
    assert first.read_bytes() == second.read_bytes()


def test_committed_manifest_is_strict_green() -> None:
    """The real file, not a fixture: the matrix it claims has to be self-consistent."""
    path = Path("eval/manifest.json")
    if not path.exists():  # pragma: no cover - before the first build
        pytest.skip("manifest not built yet")
    result = load_manifest(path, strict=True)
    assert result.ok, result.errors
    assert result.stats.total == 50
    assert result.stats.gaps() == {}
