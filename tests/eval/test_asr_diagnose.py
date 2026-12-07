"""The hard-clip diagnosis must rebuild the dataset's own recipe, not an approximation."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval.asr_backends import BackendSpec, Transcription
from eval.asr_diagnose import SNR_SWEEP, decompose, render_report, score_variants
from eval.mix import MIX_SR

REFERENCE = "one two three four five six"


def write_wav(path: Path, *, seconds: float, sample_rate: int, frequency: float = 300.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(seconds * sample_rate)
    time = np.arange(count) / sample_rate
    samples = 0.2 * np.sin(2 * np.pi * frequency * time)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(np.round(samples * 32767).astype("<i2").tobytes())
    return path


@pytest.fixture
def stems(tmp_path: Path) -> dict[str, dict[str, Any]]:
    first = write_wav(tmp_path / "speech" / "seg-a.wav", seconds=2.0, sample_rate=16_000)
    second = write_wav(tmp_path / "speech" / "seg-b.wav", seconds=1.5, sample_rate=16_000, frequency=420.0)
    return {
        "seg-a": {"id": "seg-a", "path": str(first), "transcript": "one two three"},
        "seg-b": {"id": "seg-b", "path": str(second), "transcript": "four five six"},
    }


@pytest.fixture
def beds(tmp_path: Path) -> dict[str, dict[str, Any]]:
    path = write_wav(tmp_path / "music" / "bed-1.wav", seconds=4.0, sample_rate=MIX_SR, frequency=220.0)
    return {"bed-1": {"id": "bed-1", "path": str(path)}}


def conversation_clip() -> dict[str, Any]:
    return {
        "id": "conv-en-01",
        "category": "conversation",
        "language": "en",
        "duration_s": 4.0,
        "transcript": REFERENCE,
        "recipe": {"kind": "conversation", "sources": ["seg-a", "seg-b"], "bed": "bed-1", "snr_db": 0.0},
    }


def test_every_stem_is_scored_alone_before_anything_is_mixed(stems, beds) -> None:
    variants = decompose(conversation_clip(), stems=stems, beds=beds)
    labels = [variant.label for variant in variants]
    assert labels[:3] == ["source A alone", "source B alone", "both voices, no bed"]
    assert labels[3:] == [f"both voices + bed @ {level:+g} dB" for level in SNR_SWEEP]


def test_the_collage_reproduces_the_dataset_overlap(stems, beds) -> None:
    variants = decompose(conversation_clip(), stems=stems, beds=beds)
    first, second, collage = variants[0], variants[1], variants[2]
    expected = max(len(first.samples), int(len(first.samples) * 0.45) + len(second.samples))
    assert len(collage.samples) == expected
    assert all(len(v.samples) == expected for v in variants[3:])


def test_a_requested_level_outside_the_sweep_is_kept(stems, beds) -> None:
    clip = conversation_clip()
    clip["recipe"]["snr_db"] = -2.5
    labels = [variant.label for variant in decompose(clip, stems=stems, beds=beds)]
    assert "both voices + bed @ -2.5 dB" in labels


def test_a_single_source_clip_starts_from_its_dry_stem(stems, beds) -> None:
    clip = {
        "id": "inst-ar-01",
        "category": "spoken-instruments",
        "language": "ar",
        "transcript": REFERENCE,
        "recipe": {"kind": "mix", "source": "seg-a", "bed": "bed-1", "snr_db": 0.0},
    }
    variants = decompose(clip, stems=stems, beds=beds)
    assert variants[0].label == "speech alone"
    assert [variant.label for variant in variants[1:]] == [
        "speech + bed @ +10 dB",
        "speech + bed @ +0 dB",
        "speech + bed @ -5 dB",
    ]


def test_a_clip_without_a_source_cannot_be_decomposed(stems, beds) -> None:
    with pytest.raises(ValueError, match="no source stem"):
        decompose({"id": "mus-nn-01", "recipe": {"kind": "music-only"}}, stems=stems, beds=beds)


class FakeBackend:
    def __init__(self, text: str) -> None:
        self.text = text
        self.spec = BackendSpec(id="fake", runtime="fake", licence="test", languages=("en", "ar"))

    def transcribe(self, samples: np.ndarray, sample_rate: int, *, language: str) -> Transcription:
        return Transcription(text=self.text, load_s=0.0, audio_s=len(samples) / sample_rate, transcribe_s=0.0)


def test_a_stem_is_scored_against_its_own_transcript(stems, beds) -> None:
    variants = decompose(conversation_clip(), stems=stems, beds=beds)
    # The speaker of A says only "one two three": the tool must transcribe A alone and compare it
    # with A's own three words, not with the clip's six, or the error would be manufactured.
    rows = score_variants(FakeBackend("one two three"), conversation_clip(), variants)
    assert rows[0]["reference"] == "stem transcript"
    assert rows[0]["wer"] == 0.0
    assert rows[0]["reference_words"] == 3
    # The collage carries both speakers, so it is scored against the clip reference.
    assert rows[2]["reference"] == "clip transcript"
    assert rows[2]["reference_words"] == 6
    assert rows[2]["deletions"] == 3


def test_the_shared_normaliser_is_applied(stems, beds) -> None:
    variants = decompose(conversation_clip(), stems=stems, beds=beds)
    rows = score_variants(FakeBackend("ONE two three four five six"), conversation_clip(), variants)
    assert all(row["wer"] == 0.0 for row in rows[2:])


def test_report_lists_every_variant_and_explains_how_to_read_it() -> None:
    rows = [
        {"clip": "conv-en-01", "variant": "source A alone", "note": "", "reference": "stem transcript",
         "wer": 0.05, "substitutions": 1, "deletions": 0, "insertions": 0, "reference_words": 20},
        {"clip": "conv-en-01", "variant": "both voices + bed @ 0 dB", "note": "", "reference": "clip transcript",
         "wer": 0.5, "substitutions": 4, "deletions": 5, "insertions": 1, "reference_words": 20},
    ]
    text = render_report(rows, backend_id="fake")
    assert "| `conv-en-01` | source A alone | stem transcript | 5.00 % |" in text
    assert "both voices + bed @ 0 dB" in text
    assert "How to read it" in text
    assert render_report(rows, backend_id="fake") == text
