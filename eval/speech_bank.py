"""Turn the two fetched corpora into a bank of 12-30 s speech segments (T1 step 1.3).

Why segments instead of raw utterances: every clip in the manifest is 10-60 s, and the
harness needs speech long enough to measure drop-outs and WER meaningfully. A segment is one
speaker talking, with natural 0.3-0.6 s gaps, 16 kHz mono — the rate the model will see.

Everything is deterministic: utterances are consumed in sorted order, gaps come from a seeded
generator, and the segment ids are assigned in a fixed order. Rebuilding produces byte-identical
WAVs, which is what makes a benchmark result reproducible months later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import wave
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voiceiso.audio.ffmpeg import ffmpeg

from .fetch import FetchError, load_sources, resolve_data_dir

BANK_SR = 16_000
MIN_SEGMENT_S = 12.0
MAX_SEGMENT_S = 30.0
GAP_RANGE_S = (0.3, 0.6)
DEFAULT_SEGMENTS = 60
DEFAULT_SEED = 20260512
INDEX_NAME = "index.json"


@dataclass(frozen=True)
class Utterance:
    """One corpus recording, already mono at `BANK_SR`."""

    id: str
    samples: np.ndarray
    text: str
    speaker: str

    @property
    def duration_s(self) -> float:
        return len(self.samples) / BANK_SR


@dataclass(frozen=True)
class Segment:
    """Consecutive utterances from one speaker, joined with short gaps."""

    samples: np.ndarray
    text: str
    source_ids: tuple[str, ...]
    speaker: str
    language: str

    @property
    def duration_s(self) -> float:
        return len(self.samples) / BANK_SR


# -- audio helpers -----------------------------------------------------------


def _run_ffmpeg(args: Sequence[str], *, stdin: bytes | None = None) -> bytes:
    result = subprocess.run(
        [str(ffmpeg()), "-v", "error", "-nostdin", *args],
        input=stdin,
        capture_output=True,
    )
    if result.returncode != 0:
        message = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise FetchError(f"ffmpeg failed: {message[-1] if message else 'unknown error'}")
    return result.stdout


def decode_mono(path: Path, sample_rate: int = BANK_SR) -> np.ndarray:
    """Decode any audio file to float32 mono at `sample_rate`."""
    raw = _run_ffmpeg(["-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-"])
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def resample_mono(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample float32 mono audio with ffmpeg (proper anti-aliasing, unlike interpolation)."""
    if source_rate == target_rate:
        return samples.astype(np.float32)
    raw = _run_ffmpeg(
        [
            "-f", "f32le", "-ar", str(source_rate), "-ac", "1", "-i", "pipe:0",
            "-f", "f32le", "-ar", str(target_rate), "-ac", "1", "pipe:1",
        ],
        stdin=samples.astype("<f4").tobytes(),
    )
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = BANK_SR) -> None:
    """Write 16-bit PCM mono; clipping is impossible because segments are normalised below."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def normalise(samples: np.ndarray, peak: float = 0.7) -> np.ndarray:
    """Scale a segment to a fixed peak so later SNR mixing has a known speech level."""
    peak_value = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak_value <= 0:
        return samples.astype(np.float32)
    return (samples * (peak / peak_value)).astype(np.float32)


# -- corpus readers ----------------------------------------------------------


def iter_librispeech(root: Path, *, limit: int | None = None) -> Iterable[Utterance]:
    """English: FLAC utterances plus their `.trans.txt` transcripts, interleaved by speaker.

    Round-robin over speakers keeps the bank from being one narrator; the ordering is fixed
    (sorted speaker ids), so the selection is reproducible.
    """
    by_speaker: dict[str, list[tuple[Path, str]]] = {}
    for transcript_file in sorted(root.rglob("*.trans.txt")):
        texts: dict[str, str] = {}
        for line in transcript_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            utterance_id, _, text = line.partition(" ")
            texts[utterance_id.strip()] = text.strip()
        for audio_file in sorted(transcript_file.parent.glob("*.flac")):
            text = texts.get(audio_file.stem)
            if text:
                speaker = audio_file.parent.parent.name  # LibriSpeech/<split>/<speaker>/<chapter>/
                by_speaker.setdefault(speaker, []).append((audio_file, text))

    ordered = [entry for speaker in sorted(by_speaker) for entry in by_speaker[speaker]]
    if limit is not None:
        # Interleave speakers so a small limit still covers several voices.
        queues = [by_speaker[speaker] for speaker in sorted(by_speaker)]
        ordered = []
        while len(ordered) < limit and any(queues):
            for queue in queues:
                if queue and len(ordered) < limit:
                    ordered.append(queue.pop(0))

    for audio_file, text in ordered:
        yield Utterance(
            id=f"librispeech:{audio_file.stem}",
            samples=decode_mono(audio_file),
            text=text,
            speaker=f"librispeech:{audio_file.parent.parent.name}",
        )


def iter_clartts(parquet_path: Path) -> Iterable[Utterance]:
    """Arabic: ClArTTS stores the waveform inline as float64 samples plus its own rate."""
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError:  # pragma: no cover - exercised only without the eval extra
        raise FetchError(
            "reading ClArTTS needs pyarrow: run `pip install -e \".[dev,eval]\"` (D-019)"
        ) from None

    parquet = pq.ParquetFile(parquet_path)
    for batch in parquet.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            samples = np.asarray(row["audio"], dtype=np.float32)
            rate = int(row["sampling_rate"])
            speaker = str(row["file"]).split("_arabic")[0] or "clartts"
            yield Utterance(
                id=f"clartts:{row['file']}",
                samples=resample_mono(samples, rate, BANK_SR),
                text=str(row["text"]).strip(),
                speaker=f"clartts:{speaker}",
            )


# -- segment assembly --------------------------------------------------------


def build_segments(
    utterances: Sequence[Utterance],
    *,
    language: str,
    rng: np.random.Generator,
    count: int,
    min_s: float = MIN_SEGMENT_S,
    max_s: float = MAX_SEGMENT_S,
) -> list[Segment]:
    """Join consecutive utterances of one speaker into segments of `min_s`..`max_s`.

    Utterances are used at most once and in order. A trailing run shorter than `min_s` is
    dropped rather than padded, so every segment is real speech end to end.
    """
    ordered = sorted(utterances, key=lambda item: item.id)
    segments: list[Segment] = []
    cursor = 0
    while cursor < len(ordered) and len(segments) < count:
        target = float(rng.uniform(min_s, min(max_s * 0.85, min_s * 2)))
        chunks: list[np.ndarray] = []
        texts: list[str] = []
        ids: list[str] = []
        total = 0.0
        while cursor < len(ordered):
            utterance = ordered[cursor]
            duration = utterance.duration_s
            if duration > max_s:
                cursor += 1
                continue
            gap = float(rng.uniform(*GAP_RANGE_S)) if chunks else 0.0
            if total and total + gap + duration > max_s:
                break
            if gap:
                chunks.append(np.zeros(int(round(gap * BANK_SR)), dtype=np.float32))
            chunks.append(utterance.samples)
            texts.append(utterance.text)
            ids.append(utterance.id)
            total += gap + duration
            cursor += 1
            if total >= target:
                break
        if total < min_s:
            break
        segments.append(
            Segment(
                samples=np.concatenate(chunks),
                text=" ".join(texts),
                source_ids=tuple(ids),
                speaker=ordered[cursor - 1].speaker,
                language=language,
            )
        )
    return segments


def interleave(per_speaker: dict[str, list[Segment]], count: int) -> list[Segment]:
    """Take segments from each speaker in turn, so the bank covers many voices."""
    queues = {speaker: list(segments) for speaker, segments in sorted(per_speaker.items())}
    chosen: list[Segment] = []
    while len(chosen) < count and any(queues.values()):
        for speaker in sorted(queues):
            if queues[speaker] and len(chosen) < count:
                chosen.append(queues[speaker].pop(0))
    return chosen


def group_by_speaker(utterances: Iterable[Utterance]) -> dict[str, list[Utterance]]:
    grouped: dict[str, list[Utterance]] = {}
    for utterance in utterances:
        grouped.setdefault(utterance.speaker, []).append(utterance)
    return grouped


# -- bank writer -------------------------------------------------------------


def build_bank(
    data_dir: Path,
    *,
    language: str,
    utterances: Iterable[Utterance],
    count: int,
    seed: int,
    force: bool = False,
    progress: bool = True,
) -> Path:
    """Write `data_dir/speech_bank/<language>/` plus its index. Idempotent unless `force`."""
    bank_dir = data_dir / "speech_bank" / language
    index_path = bank_dir / INDEX_NAME
    grouped = group_by_speaker(utterances)

    if index_path.exists() and not force:
        if progress:
            existing = json.loads(index_path.read_text(encoding="utf-8"))
            print(f"{language}: bank already built ({len(existing['segments'])} segments) in {bank_dir}")
        return index_path

    per_speaker: dict[str, list[Segment]] = {}
    for position, speaker in enumerate(sorted(grouped)):
        rng = np.random.default_rng([seed, position])  # per speaker: stable under any ordering
        per_speaker[speaker] = build_segments(
            grouped[speaker], language=language, rng=rng, count=count
        )

    chosen = interleave(per_speaker, count)
    if not chosen:
        raise FetchError(f"{language}: no segment could be built; check the corpus was unpacked")

    entries = []
    for number, segment in enumerate(chosen, start=1):
        segment_id = f"seg-{language}-{number:03d}"
        relative = Path("speech_bank") / language / f"{segment_id}.wav"
        write_wav(data_dir / relative, normalise(segment.samples))
        entries.append(
            {
                "id": segment_id,
                "language": language,
                "speaker": segment.speaker,
                "path": str(Path("eval") / "data" / relative),
                "duration_s": round(segment.duration_s, 3),
                "sample_rate": BANK_SR,
                "channels": 1,
                "transcript": segment.text,
                "source_ids": list(segment.source_ids),
                "checksum_sha256": hashlib.sha256((data_dir / relative).read_bytes()).hexdigest(),
            }
        )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "language": language,
        "seed": seed,
        "min_seconds": MIN_SEGMENT_S,
        "max_seconds": MAX_SEGMENT_S,
        "sample_rate": BANK_SR,
        "segments": entries,
    }
    index_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if progress:
        total = sum(entry["duration_s"] for entry in entries)
        print(f"{language}: {len(entries)} segments, {total / 60:.1f} min in {bank_dir}")
    return index_path


def load_index(data_dir: Path, language: str) -> list[dict]:
    path = data_dir / "speech_bank" / language / INDEX_NAME
    if not path.exists():
        raise FetchError(f"no speech bank for '{language}' at {path}; run `python -m eval.speech_bank`")
    return json.loads(path.read_text(encoding="utf-8"))["segments"]


def summarise(bank: dict[str, list[dict]]) -> str:
    lines = ["speech bank"]
    for language, segments in bank.items():
        durations = [entry["duration_s"] for entry in segments]
        speakers = {entry["speaker"] for entry in segments}
        lines.append(
            f"  {language}: {len(segments)} segments, {sum(durations) / 60:.1f} min, "
            f"{len(speakers)} speakers, {min(durations):.1f}-{max(durations):.1f} s"
        )
    return "\n".join(lines)


# -- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.speech_bank",
        description="Build 12-30 s speech segments from the fetched corpora.",
    )
    parser.add_argument("--segments", type=int, default=DEFAULT_SEGMENTS, help="segments per language")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="gap-length seed")
    parser.add_argument("--data-dir", help="override the data directory")
    parser.add_argument("--force", action="store_true", help="rebuild even if a bank exists")
    parser.add_argument("--stats", action="store_true", help="print the bank summary and exit")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir)
    progress = not args.quiet

    try:
        if args.stats:
            bank = {
                language: load_index(data_dir, language) for language in ("en", "ar")
            }
            print(summarise(bank))
            return 0

        sources = load_sources()
        librispeech_root = data_dir / sources["librispeech-dev-clean"].extract_to / "LibriSpeech" / "dev-clean"
        clartts_path = data_dir / sources["clartts-test"].target
        for path, hint in ((librispeech_root, "librispeech-dev-clean"), (clartts_path, "clartts-test")):
            if not path.exists():
                raise FetchError(f"missing {path}; run `python -m eval.fetch --only {hint}` first")

        # Interleaving by speaker inside the reader means a few hundred utterances already
        # cover a dozen voices; 400 is ~2 000 s of speech, plenty for 60 segments of 20 s.
        english = iter_librispeech(librispeech_root, limit=400)
        build_bank(
            data_dir, language="en", utterances=english,
            count=args.segments, seed=args.seed, force=args.force, progress=progress,
        )
        arabic = iter_clartts(clartts_path)
        build_bank(
            data_dir, language="ar", utterances=arabic,
            count=args.segments, seed=args.seed + 1, force=args.force, progress=progress,
        )
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(summarise({language: load_index(data_dir, language) for language in ("en", "ar")}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
