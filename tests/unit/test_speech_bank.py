"""Speech bank (T1 step 1.3): segment assembly, corpus readers, reproducible output.

The corpora themselves are not committed, so the readers are tested on synthetic stand-ins
built here (a FLAC plus `.trans.txt` laid out like LibriSpeech, a parquet shaped like ClArTTS)
while the segmentation logic is tested on in-memory utterances.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from eval import speech_bank
from eval.fetch import FetchError
from eval.speech_bank import (
    BANK_SR,
    Segment,
    Utterance,
    build_bank,
    build_segments,
    decode_mono,
    interleave,
    iter_clartts,
    iter_librispeech,
    load_index,
    normalise,
    resample_mono,
    summarise,
    write_wav,
)
from voiceiso.audio.ffmpeg import ffmpeg


def _ffmpeg(*args: str) -> None:
    result = subprocess.run([str(ffmpeg()), "-v", "error", "-nostdin", "-y", *args], capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", "replace"))


def tone(seconds: float, freq: float = 220.0, rate: int = BANK_SR) -> np.ndarray:
    t = np.arange(int(round(seconds * rate)), dtype=np.float32) / rate
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def utterance(index: int, seconds: float = 4.0, speaker: str = "spk-a") -> Utterance:
    return Utterance(
        id=f"librispeech:utt-{index:03d}",
        samples=tone(seconds, freq=180.0 + index),
        text=f"words number {index}",
        speaker=speaker,
    )


# -- segmentation ------------------------------------------------------------


def test_segments_respect_bounds_and_use_each_utterance_once() -> None:
    utterances = [utterance(index) for index in range(30)]
    segments = build_segments(
        utterances, language="en", rng=np.random.default_rng(7), count=5
    )

    assert 0 < len(segments) <= 5
    for segment in segments:
        assert 12.0 <= segment.duration_s <= 30.0, segment.duration_s
        assert segment.text.strip()
        assert segment.samples.dtype == np.float32
    used = [source_id for segment in segments for source_id in segment.source_ids]
    assert len(used) == len(set(used)), "an utterance must not appear in two segments"
    assert all(segment.language == "en" for segment in segments)


def test_segments_keep_transcript_order() -> None:
    utterances = [utterance(index) for index in range(6)]
    segments = build_segments(utterances, language="en", rng=np.random.default_rng(1), count=3)
    first = segments[0]
    assert first.text.split("words number ")[1].strip().isdigit()
    ids = [int(source_id.split("-")[-1]) for source_id in first.source_ids]
    assert ids == sorted(ids)


def test_short_corpus_yields_no_segment() -> None:
    segments = build_segments(
        [utterance(0, 4.0), utterance(1, 4.0)], language="en", rng=np.random.default_rng(1), count=3
    )
    assert segments == []


def test_oversized_utterance_is_skipped() -> None:
    utterances = [utterance(0, 40.0), *[utterance(index) for index in range(1, 10)]]
    segments = build_segments(utterances, language="en", rng=np.random.default_rng(1), count=1)
    assert segments, "the long utterance must not swallow the whole budget"
    assert "utt-000" not in segments[0].source_ids


def test_segmentation_is_deterministic() -> None:
    utterances = [utterance(index) for index in range(20)]
    first = build_segments(utterances, language="en", rng=np.random.default_rng(99), count=4)
    second = build_segments(utterances, language="en", rng=np.random.default_rng(99), count=4)
    assert [segment.text for segment in first] == [segment.text for segment in second]
    for left, right in zip(first, second, strict=True):
        assert hashlib.sha256(left.samples.tobytes()).hexdigest() == hashlib.sha256(
            right.samples.tobytes()
        ).hexdigest()


def test_different_seed_changes_gaps() -> None:
    utterances = [utterance(index) for index in range(20)]
    a = build_segments(utterances, language="en", rng=np.random.default_rng(1), count=4)
    b = build_segments(utterances, language="en", rng=np.random.default_rng(2), count=4)
    assert [segment.duration_s for segment in a] != [segment.duration_s for segment in b]


def test_interleave_visits_speakers_in_turn() -> None:
    def seg(speaker: str, tag: str) -> Segment:
        return Segment(
            samples=tone(1.0), text=tag, source_ids=(tag,), speaker=speaker, language="en"
        )

    chosen = interleave({"spk-b": [seg("spk-b", "b1"), seg("spk-b", "b2")], "spk-a": [seg("spk-a", "a1")]}, 3)
    assert [segment.text for segment in chosen] == ["a1", "b1", "b2"]


# -- audio helpers -----------------------------------------------------------


def test_decode_mono_resamples_and_downmixes(tmp_path: Path) -> None:
    source = tmp_path / "stereo48k.wav"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-ac", "2", "-ar", "48000", str(source))
    samples = decode_mono(source)
    assert samples.dtype == np.float32
    assert len(samples) == pytest.approx(2 * BANK_SR, abs=2)
    assert float(np.max(np.abs(samples))) > 0.1


def test_resample_mono_preserves_length_and_level() -> None:
    source_rate = 40_100
    samples = tone(1.0, freq=200.0, rate=source_rate)
    resampled = resample_mono(samples, source_rate, BANK_SR)
    assert len(resampled) == pytest.approx(BANK_SR, abs=3)
    assert float(np.max(np.abs(resampled))) == pytest.approx(0.3, abs=0.05)


def test_resample_is_a_no_op_at_the_same_rate() -> None:
    samples = tone(0.1)
    assert np.array_equal(resample_mono(samples, BANK_SR, BANK_SR), samples)


def test_normalise_sets_the_peak() -> None:
    samples = tone(0.5) * 0.1
    assert float(np.max(np.abs(normalise(samples)))) == pytest.approx(0.7, abs=1e-6)
    assert np.array_equal(normalise(np.zeros(10, dtype=np.float32)), np.zeros(10, dtype=np.float32))


def test_write_wav_is_16_bit_mono(tmp_path: Path) -> None:
    path = tmp_path / "seg.wav"
    write_wav(path, tone(1.0))
    with wave.open(str(path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == BANK_SR
        assert handle.getnframes() == BANK_SR


# -- corpus readers ----------------------------------------------------------


def make_librispeech_tree(root: Path, speakers: tuple[str, ...] = ("1001", "1002")) -> Path:
    split = root / "LibriSpeech" / "dev-clean"
    for speaker in speakers:
        chapter = split / speaker / "1"
        chapter.mkdir(parents=True)
        lines = []
        for number in range(2):
            stem = f"{speaker}-1-{number:04d}"
            _ffmpeg("-f", "lavfi", "-i", "sine=frequency=300:duration=5", "-ar", "16000", "-ac", "1", str(chapter / f"{stem}.flac"))
            lines.append(f"{stem} SPOKEN WORDS {speaker} {number}")
        (chapter / f"{speaker}-1.trans.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return split


def test_iter_librispeech_reads_transcripts(tmp_path: Path) -> None:
    split = make_librispeech_tree(tmp_path)
    utterances = list(iter_librispeech(split))
    assert len(utterances) == 4
    assert {item.speaker for item in utterances} == {"librispeech:1001", "librispeech:1002"}
    first = utterances[0]
    assert first.id == "librispeech:1001-1-0000"
    assert first.text == "SPOKEN WORDS 1001 0"
    assert len(first.samples) == pytest.approx(5 * BANK_SR, abs=2)


def test_iter_librispeech_limit_interleaves_speakers(tmp_path: Path) -> None:
    split = make_librispeech_tree(tmp_path)
    speakers = [item.speaker for item in iter_librispeech(split, limit=2)]
    assert speakers == ["librispeech:1001", "librispeech:1002"]


def test_iter_clartts_reads_inline_audio(tmp_path: Path) -> None:
    pyarrow = pytest.importorskip("pyarrow", reason="needs the eval extra (D-019)")
    del pyarrow
    import pyarrow as pa
    import pyarrow.parquet as pq

    rate = 40_100
    samples = tone(2.0, freq=250.0, rate=rate).astype(np.float64)
    table = pa.table(
        {
            "text": pa.array(["كَلِمَاتٌ لِلِاخْتِبَارِ"], type=pa.string()),
            "file": pa.array(["ch_01_arabic_tts_dataset_1.wav"], type=pa.string()),
            "audio": pa.array([samples.tolist()], type=pa.list_(pa.float64())),
            "sampling_rate": pa.array([rate], type=pa.int64()),
            "duration": pa.array([2.0], type=pa.float64()),
        }
    )
    path = tmp_path / "test.parquet"
    pq.write_table(table, path)

    utterances = list(iter_clartts(path))
    assert len(utterances) == 1
    item = utterances[0]
    assert item.text == "كَلِمَاتٌ لِلِاخْتِبَارِ"
    assert item.speaker == "clartts:ch_01"
    assert len(item.samples) == pytest.approx(2 * BANK_SR, abs=3)


# -- bank writer -------------------------------------------------------------


def test_build_bank_writes_index_and_audio(tmp_path: Path) -> None:
    utterances = [utterance(index) for index in range(24)]
    index_path = build_bank(
        tmp_path, language="en", utterances=utterances, count=3, seed=5, progress=False
    )
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert payload["language"] == "en" and payload["sample_rate"] == BANK_SR
    segments = payload["segments"]
    assert len(segments) == 3
    for entry in segments:
        assert entry["id"].startswith("seg-en-")
        assert 12.0 <= entry["duration_s"] <= 30.0
        audio = tmp_path / "speech_bank" / "en" / f"{entry['id']}.wav"
        assert audio.exists()
        assert hashlib.sha256(audio.read_bytes()).hexdigest() == entry["checksum_sha256"]
        with wave.open(str(audio), "rb") as handle:
            assert handle.getframerate() == BANK_SR


def test_rebuild_is_byte_identical_and_cached(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    utterances = [utterance(index) for index in range(24)]
    index_path = build_bank(tmp_path, language="en", utterances=utterances, count=2, seed=5, progress=False)
    first = index_path.read_bytes()

    again = build_bank(tmp_path, language="en", utterances=utterances, count=2, seed=5, progress=True)
    assert "already built" in capsys.readouterr().out
    assert again.read_bytes() == first

    forced = build_bank(
        tmp_path, language="en", utterances=utterances, count=2, seed=5, force=True, progress=False
    )
    assert forced.read_bytes() == first, "rebuilding with the same seed must be reproducible"


def test_build_bank_without_material_fails(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="no segment"):
        build_bank(tmp_path, language="ar", utterances=[utterance(0, 3.0)], count=2, seed=1, progress=False)


def test_load_index_reports_a_missing_bank(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="no speech bank"):
        load_index(tmp_path, "en")


def test_summarise_counts_speakers(tmp_path: Path) -> None:
    build_bank(
        tmp_path,
        language="en",
        utterances=[utterance(index, speaker=f"spk-{index % 2}") for index in range(20)],
        count=2,
        seed=3,
        progress=False,
    )
    text = summarise({"en": load_index(tmp_path, "en")})
    assert "segments" in text and "speakers" in text
