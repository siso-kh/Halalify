"""Why does a clip score badly? Decompose it back into its stems and re-score (T3 follow-up).

A high WER is only useful if it says *whose* failure it is. Two clips in the T3 subset score
47–97 % on every backend, and "the recogniser is bad" is not an explanation until the clip is
taken apart. This module rebuilds each clip from the stems the dataset generator used:

* every source segment **alone**, scored against its own transcript — if that is low, the
  reference does match its audio and the reference is not the problem;
* the conversation **collage without the bed** — isolates the cost of two voices overlapping;
* the clip **with the bed at a sweep of SNRs** — isolates the cost of the music.

The variants are built with the same functions that built the dataset (`eval.mix.conversation`,
`eval.mix.mix_at_snr`), so the decomposition is the dataset's own recipe, not a re-derivation.

Run: `python -m eval.asr_diagnose --report` (writes `docs/reports/hard-clips-diagnosis.md`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .asr import word_error_rate
from .asr_backends import AsrBackend, BackendError, build_backend
from .fetch import FetchError, resolve_data_dir
from .mix import MIX_SR, conversation, mix_at_snr
from .music import load_index as load_music_index
from .speech_bank import decode_mono

MANIFEST_PATH = Path("eval/manifest.json")
REPORT_PATH = Path("docs/reports/hard-clips-diagnosis.md")
#: The clips this exists for: one per hard condition, both scoring badly on every backend.
DEFAULT_CLIPS = ("conv-en-01", "inst-ar-01")
#: Same sweep the dataset uses, so a rebuilt clip lands on a level the report can compare.
SNR_SWEEP = (10.0, 0.0, -5.0)


@dataclass(frozen=True)
class Variant:
    """One rebuilt version of a clip: what was removed from it, its audio, and its reference.

    `reference` is None for anything that still contains the whole clip's speech, which is then
    scored against the clip transcript. A stem played alone is scored against *its own*
    transcript: comparing it with the other speaker's words would manufacture the error this tool
    exists to attribute.
    """

    label: str
    note: str
    samples: np.ndarray
    sample_rate: int
    reference: str | None = None
    reference_label: str = "clip transcript"


def load_stems(data_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """The speech-bank segments and music beds by id, as the dataset indexed them."""
    stems: dict[str, dict[str, Any]] = {}
    for language in ("en", "ar"):
        path = data_dir / "speech_bank" / language / "index.json"
        if path.is_file():
            for segment in json.loads(path.read_text(encoding="utf-8"))["segments"]:
                stems[segment["id"]] = segment
    beds = {
        bed["id"]: bed
        for bed in load_music_index(data_dir)
    } if (data_dir / "music" / "index.json").is_file() else {}
    if not stems:
        raise FetchError(f"no speech bank under {data_dir}; build the dataset first (T1)")
    return stems, beds


def _audio(entry: dict[str, Any]) -> np.ndarray:
    path = Path(entry["path"])
    if not path.is_file():
        raise FetchError(f"stem audio missing: {path}")
    return decode_mono(path, MIX_SR)


def decompose(
    clip: dict[str, Any],
    *,
    stems: dict[str, dict[str, Any]],
    beds: dict[str, dict[str, Any]],
    snr_sweep: Sequence[float] = SNR_SWEEP,
) -> list[Variant]:
    """Rebuild a clip's parts: each stem alone, the collage, then the bed sweep."""
    recipe = clip.get("recipe") or {}
    variants: list[Variant] = []

    if recipe.get("kind") == "conversation":
        sources = recipe.get("sources") or []
        if len(sources) != 2:
            raise ValueError(f"{clip['id']}: a conversation needs exactly two sources")
        first, second = (_audio(stems[source]) for source in sources)
        variants.append(
            Variant(
                "source A alone",
                f"dry stem {sources[0]}",
                first,
                MIX_SR,
                reference=stems[sources[0]].get("transcript"),
                reference_label="stem transcript",
            )
        )
        variants.append(
            Variant(
                "source B alone",
                f"dry stem {sources[1]}",
                second,
                MIX_SR,
                reference=stems[sources[1]].get("transcript"),
                reference_label="stem transcript",
            )
        )
        collage = conversation(first, second)
        variants.append(
            Variant("both voices, no bed", "same overlap as the clip, music removed", collage, MIX_SR)
        )
        bed_id = recipe.get("bed")
        if bed_id:
            bed = _audio(beds[bed_id])
            for snr in _sweep(recipe.get("snr_db"), snr_sweep):
                mixed = mix_at_snr(collage, bed, snr).samples
                variants.append(
                    Variant(
                        f"both voices + bed @ {snr:+g} dB",
                        f"bed {bed_id} added at the dataset's level",
                        mixed,
                        MIX_SR,
                    )
                )
        return variants

    source = recipe.get("source")
    if not source:
        raise ValueError(f"{clip['id']}: no source stem in its recipe; nothing to decompose")
    speech = _audio(stems[source])
    variants.append(
        Variant(
            "speech alone",
            f"dry stem {source}",
            speech,
            MIX_SR,
            reference=stems[source].get("transcript"),
            reference_label="stem transcript",
        )
    )
    bed_id = recipe.get("bed")
    if bed_id:
        bed = _audio(beds[bed_id])
        for snr in _sweep(recipe.get("snr_db"), snr_sweep):
            mixed = mix_at_snr(speech, bed, snr).samples
            variants.append(
                Variant(
                    f"speech + bed @ {snr:+g} dB",
                    f"bed {bed_id} at the dataset's level",
                    mixed,
                    MIX_SR,
                )
            )
    return variants


def _sweep(requested: float | None, sweep: Sequence[float]) -> list[float]:
    """The sweep, with the clip's own level included exactly once and first among its names."""
    levels = list(sweep)
    if requested is not None and not any(abs(requested - level) < 0.5 for level in levels):
        levels.append(float(requested))
    return levels


def score_variants(
    backend: AsrBackend,
    clip: dict[str, Any],
    variants: Sequence[Variant],
    *,
    progress: bool = False,
) -> list[dict[str, Any]]:
    """Transcribe every variant and score it against the reference that belongs to it."""
    clip_reference = clip.get("transcript")
    if not isinstance(clip_reference, str) or not clip_reference.strip():
        raise ValueError(f"{clip['id']}: no reference transcript; nothing to compare against")
    language = clip.get("language")
    rows: list[dict[str, Any]] = []
    for variant in variants:
        reference = variant.reference or clip_reference
        try:
            result = backend.transcribe(variant.samples, variant.sample_rate, language=language)
        except BackendError as exc:
            rows.append({"clip": clip["id"], "variant": variant.label, "error": str(exc)})
            continue
        errors = word_error_rate(reference, result.text)
        rows.append(
            {
                "clip": clip["id"],
                "category": clip["category"],
                "variant": variant.label,
                "note": variant.note,
                "reference": variant.reference_label,
                "wer": round(errors.rate, 4),
                "substitutions": errors.substitutions,
                "deletions": errors.deletions,
                "insertions": errors.insertions,
                "reference_words": errors.reference_words,
            }
        )
        if progress:
            print(f"  {clip['id']:<12} {variant.label:<30} wer {errors.rate:.4f}", flush=True)
    return rows


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f} %"


def render_report(rows: Sequence[dict[str, Any]], *, backend_id: str) -> str:
    """The diagnosis as a table anyone can re-run."""
    clips: list[str] = []
    for row in rows:
        if row["clip"] not in clips:
            clips.append(row["clip"])
    lines = [
        "# Why `conv-en-01` and `inst-ar-01` score 47–97 % WER",
        "",
        "Generated by `python -m eval.asr_diagnose --report`. Do not edit by hand.",
        "",
        "Two clips in the T3 subset score far worse than the rest on **every** backend, which reads",
        "like a broken reference or a broken metric. This rebuilds each clip from the stems the",
        "dataset generator used and scores every part with the same recogniser and the same",
        "normalisation, so the number can be attributed to a cause instead of an opinion.",
        "",
        f"Backend: `{backend_id}`. All variants are rebuilt at {MIX_SR // 1000} kHz with the same",
        "functions that built the dataset (`eval.mix.conversation`, `eval.mix.mix_at_snr`).",
        "",
        "| clip | variant | reference | WER | sub | del | ins | ref words |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        if "error" in row:
            lines.append(
                f"| `{row['clip']}` | {row['variant']} | — | not scored: {row['error']} | | | | |"
            )
            continue
        lines.append(
            f"| `{row['clip']}` | {row['variant']} | {row['reference']} | {_pct(row['wer'])} | "
            f"{row['substitutions']} | {row['deletions']} | {row['insertions']} | "
            f"{row['reference_words']} |"
        )
    lines.extend(
        [
            "",
            "## How to read it",
            "",
            "* **Every stem alone** is scored against that stem's own transcript. A low number there",
            "  means the reference does match its audio, so a high number on the full clip belongs",
            "  to the mix, not to the transcript.",
            "* **The collage without the bed** isolates the two speakers: whatever WER appears there",
            "  is the cost of two voices in one channel, which no single-stream separator can undo.",
            "* **The bed sweep** isolates the music: the same speech, the same recogniser, only the",
            "  music level changes.",
            "* The numbers are absolute WER. The harness always scores a *delta* against the same",
            "  input, so a clip that starts at 65 % is still usable as long as its delta is small —",
            "  it is just not evidence about a recogniser or a reference being wrong.",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(
    clips: Sequence[str] = DEFAULT_CLIPS,
    *,
    backend_id: str = "faster-whisper-small",
    manifest_path: Path = MANIFEST_PATH,
    data_dir: Path | None = None,
    path: Path = REPORT_PATH,
) -> Path:
    """Run the decomposition for `clips` and write the report."""
    if not manifest_path.is_file():
        raise FetchError(f"no manifest at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {clip["id"]: clip for clip in manifest["clips"]}
    unknown = [clip_id for clip_id in clips if clip_id not in by_id]
    if unknown:
        raise FetchError(f"no such clip(s) in the manifest: {', '.join(unknown)}")
    resolved = resolve_data_dir(str(data_dir) if data_dir else None)
    stems, beds = load_stems(resolved)
    backend = build_backend(backend_id)
    rows: list[dict[str, Any]] = []
    for clip_id in clips:
        clip = by_id[clip_id]
        print(f"== {clip_id} ({clip['category']}, {clip['language']})", flush=True)
        rows.extend(score_variants(backend, clip, decompose(clip, stems=stems, beds=beds), progress=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(rows, backend_id=backend_id), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.asr_diagnose",
        description="Decompose a clip into stems and re-score each part, to attribute a high WER.",
    )
    parser.add_argument("--clip", action="append", dest="clips", help="clip id (repeatable)")
    parser.add_argument("--backend", default="faster-whisper-small")
    parser.add_argument("--report", action="store_true", help=f"write {REPORT_PATH}")
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--data-dir")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    clips = tuple(args.clips) if args.clips else DEFAULT_CLIPS
    try:
        path = write_report(
            clips,
            backend_id=args.backend,
            manifest_path=Path(args.manifest),
            data_dir=Path(args.data_dir) if args.data_dir else None,
        )
    except (FetchError, ValueError, BackendError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.report:
        print(f"report: {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
