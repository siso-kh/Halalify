"""Compare transcription backends on the evaluation clips (T3 step 3.0).

The harness's WER is only as trustworthy as the recogniser producing it, so this benchmark runs
the same audio through every available backend and reports where they disagree. "Best in each
situation" is answered per language and per category, because the interesting cases are exactly
where a recogniser struggles: phone-band audio, music under talk, and Arabic.

Method, kept deliberately boring so the numbers mean something:

* the **same clips** for every backend, decoded at their manifest rate and resampled to 16 kHz
  exactly once, inside the adapter;
* the **whole clip** transcribed in one pass — no VAD, no chunking, no language auto-detection
  beyond the clip's own recorded language;
* WER against the manifest transcript, normalised by `eval.normalize_text` on both sides, with the
  edit operations pooled by reference words across clips (pooled WER, not a mean of ratios, so a
  short clip cannot weigh as much as a long one);
* **RTF excludes model loading**, which is reported separately, because a load is paid once per
  app session while a transcription is paid per file;
* one backend per process, so the peak RSS in the table belongs to that backend alone.

Run: `python -m eval.asr_benchmark --all` then `--report`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .asr import word_error_rate
from .asr_backends import (
    BUILDERS,
    AsrBackend,
    BackendError,
    Transcription,
    build_backend,
)
from .fetch import FetchError, resolve_data_dir
from .pipeline import clip_path, load_clip

MANIFEST_PATH = Path("eval/manifest.json")
RESULTS_DIR = Path("eval/results/asr")
REPORT_PATH = Path("docs/reports/asr-backends.md")
#: The T3 subset: both languages, every category, both controls.
SUBSET = (
    "lec-en-01",
    "lec-ar-01",
    "news-en-01",
    "inst-ar-01",
    "conv-en-01",
    "phone-en-01",
    "phone-ar-01",
    "spch-en-01",
    "spch-ar-01",
    "mus-nn-01",
    "mus-nn-02",
    "sil-nn-01",
)
SPOKEN = ("en", "ar")


def peak_rss_mb() -> float:
    """Peak resident set of this process: the model's real footprint, not an estimate."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def select_clips(manifest: dict[str, Any], *, clips: Sequence[str] | None, limit: int | None) -> list[dict[str, Any]]:
    wanted = list(clips) if clips else list(SUBSET)
    by_id = {clip["id"]: clip for clip in manifest["clips"]}
    unknown = [clip_id for clip_id in wanted if clip_id not in by_id]
    if unknown:
        raise FetchError(f"no such clip(s) in the manifest: {', '.join(unknown)}")
    selected = [by_id[clip_id] for clip_id in wanted]
    return selected[:limit] if limit is not None else selected


def clip_caveats(clip: dict[str, Any]) -> list[str]:
    """Why this clip's *absolute* WER is mostly the input, derived from its recipe alone.

    The harness scores a delta against the same input, so a clip that starts at 65 % is still a
    usable measurement. But a reader comparing absolute columns deserves to know that the number
    was earned by the mix rather than lost by the backend, so the reason travels with the row.
    """
    recipe = clip.get("recipe") or {}
    caveats: list[str] = []
    if recipe.get("overlap"):
        caveats.append(
            "two speakers overlap in time; the reference is their transcripts concatenated in "
            "source order, which a single-stream transcript cannot reproduce"
        )
    snr = recipe.get("snr_db")
    if isinstance(snr, (int, float)) and snr <= 0.0:
        level = 0.0 if snr == 0 else snr  # the dataset records -0.0; "-0 dB" reads as a bug
        caveats.append(f"music at {level:+g} dB SNR: the bed is as loud as the speech")
    return caveats


def score_clip(
    backend: AsrBackend,
    clip: dict[str, Any],
    *,
    data_dir: Path,
) -> dict[str, Any]:
    """Transcribe one clip and score it. A clip without a transcript is unscored, not zero."""
    language = clip.get("language")
    row: dict[str, Any] = {
        "id": clip["id"],
        "category": clip["category"],
        "language": language,
        "duration_s": float(clip["duration_s"]),
    }
    caveats = clip_caveats(clip)
    if caveats:
        row["caveats"] = caveats
    reference = clip.get("transcript")
    if not isinstance(reference, str) or not reference.strip():
        row["error"] = "no reference transcript"
        return row
    if language not in SPOKEN:
        row["error"] = f"language '{language}' not scored"
        return row
    samples = load_clip(clip_path(clip, data_dir), int(clip["sample_rate"]))
    try:
        result: Transcription = backend.transcribe(samples, int(clip["sample_rate"]), language=language)
    except BackendError as exc:
        row["error"] = str(exc)
        return row
    errors = word_error_rate(reference, result.text)
    row.update(
        text=result.text,
        load_s=result.load_s,
        transcribe_s=result.transcribe_s,
        rtf=round(result.rtf, 4),
        wer=round(errors.rate, 4),
        substitutions=errors.substitutions,
        deletions=errors.deletions,
        insertions=errors.insertions,
        reference_words=errors.reference_words,
    )
    return row


def pooled_wer(rows: Sequence[dict[str, Any]], *, language: str | None = None) -> float | None:
    """Total edit operations over total reference words: pooled, so long clips count more."""
    scored = [
        row
        for row in rows
        if "wer" in row and (language is None or row["language"] == language)
    ]
    words = sum(int(row["reference_words"]) for row in scored)
    if not words:
        return None
    errors = sum(
        int(row["substitutions"]) + int(row["deletions"]) + int(row["insertions"]) for row in scored
    )
    return round(errors / words, 4)


def _median(values: Sequence[float]) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    middle = len(ordered) // 2
    return round(ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2, 3)


def run_backend(
    backend: AsrBackend,
    *,
    manifest: dict[str, Any],
    data_dir: Path,
    clips: Sequence[str] | None = None,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score one backend over the selected clips and write `eval/results/asr/<id>.json`."""
    emit = progress or (lambda line: print(line, flush=True))
    selected = select_clips(manifest, clips=clips, limit=limit)
    rows: list[dict[str, Any]] = []
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for position, clip in enumerate(selected, start=1):
        row = score_clip(backend, clip, data_dir=data_dir)
        rows.append(row)
        detail = f"wer {row['wer']:.4f}" if "wer" in row else f"skipped: {row.get('error', '?')}"
        emit(f"[{position:>2}/{len(selected)}] {row['id']:<14} {detail}")

    payload = {
        "backend": asdict(backend.spec),
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {"cpu_count": os.cpu_count(),
                 "platform": platform.platform(),
                 "python": platform.python_version()},
        "peak_rss_mb": peak_rss_mb(),
        "clips": rows,
        "summary": {
            "wer_en": pooled_wer(rows, language="en"),
            "wer_ar": pooled_wer(rows, language="ar"),
            "wer_all": pooled_wer(rows),
            "rtf_median": _median([row["rtf"] for row in rows if "rtf" in row]),
            # The load is paid on the first clip only, so the maximum — not the median — is the
            # one-off cost this backend imposes at start-up.
            "load_s": max((row["load_s"] for row in rows if row.get("load_s") is not None), default=None),
            "scored_clips": sum(1 for row in rows if "wer" in row),
            "unscored_clips": sum(1 for row in rows if "error" in row),
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{backend.spec.id}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    emit(f"results: {path}")
    return payload


def load_results(directory: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    if not directory.is_dir():
        raise FetchError(f"no results in {directory}; run `python -m eval.asr_benchmark --backend <name>`")
    return [
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))
    ]


# -- report ------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    lines = [
        "| " + " | ".join(str(cell).ljust(width) for cell, width in zip(header, widths)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).ljust(width) for cell, width in zip(row, widths)) + " |")
    return "\n".join(lines)


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f} %"


def _mb(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f} MB"


def _best_by_category(results: Sequence[dict[str, Any]]) -> list[tuple[str, str, float, str]]:
    """(category, winning backend, its WER, runner-up summary) — the 'which one where' answer."""
    by_category: dict[str, dict[str, tuple[float, int]]] = defaultdict(dict)
    for result in results:
        name = result["backend"]["id"]
        for row in result["clips"]:
            if "wer" not in row:
                continue
            category = row["category"]
            errors = row["substitutions"] + row["deletions"] + row["insertions"]
            words, total = by_category[category].get(name, (0.0, 0))
            by_category[category][name] = (words + errors, total + row["reference_words"])
    winners = []
    for category in sorted(by_category):
        rates = {
            name: errors / words for name, (errors, words) in by_category[category].items() if words
        }
        if not rates:
            continue
        best = min(rates, key=rates.get)
        others = ", ".join(
            f"{name} {rate * 100:.2f} %" for name, rate in sorted(rates.items(), key=lambda item: item[1])
            if name != best
        )
        winners.append((category, best, rates[best], others or "only backend run"))
    return winners


def _caveat_rows(
    results: Sequence[dict[str, Any]],
) -> list[tuple[str, dict[str, float], str]]:
    """(clip, WER per backend, joined caveats) for every clip that carries a caveat."""
    order: list[str] = []
    values: dict[str, dict[str, float]] = {}
    caveats: dict[str, list[str]] = {}
    for result in results:
        name = result["backend"]["id"]
        for row in result["clips"]:
            if not row.get("caveats"):
                continue
            if row["id"] not in caveats:
                order.append(row["id"])
                caveats[row["id"]] = list(row["caveats"])
            if "wer" in row:
                values.setdefault(row["id"], {})[name] = float(row["wer"])
    return [(clip_id, values.get(clip_id, {}), "; ".join(caveats[clip_id])) for clip_id in order]


def render_report(results: Sequence[dict[str, Any]], *, expected: Sequence[str] = tuple(BUILDERS)) -> str:
    order = {name: index for index, name in enumerate(expected)}
    results = sorted(results, key=lambda item: order.get(item["backend"]["id"], len(order)))
    lines: list[str] = [
        "# ASR backends: which transcriber should measure WER?",
        "",
        "Generated by `python -m eval.asr_benchmark --report`. Do not edit by hand.",
        "",
        "The harness scores speech clarity as a WER delta, so the recogniser that produces the number",
        "is part of the instrument. This compares the candidates on the same clips, with the same",
        "normalisation (`eval.normalize_text`) on reference and hypothesis, and reports where they",
        "differ — per language and per category, because that is where \"best\" changes.",
        "",
        "## Backends",
        "",
    ]
    spec_rows = []
    for result in results:
        spec = result["backend"]
        sizes = spec.get("size_bytes") or {}
        spec_rows.append(
            (
                spec["id"],
                spec["runtime"],
                spec["licence"],
                _mb(sizes.get("en", 0) / (1 << 20) if sizes else None),
                _mb(sizes.get("ar", 0) / (1 << 20) if sizes else None),
                str(result.get("peak_rss_mb", "—")),
            )
        )
    lines.append(_table(("backend", "runtime", "licence", "size en", "size ar", "peak RSS MB"), spec_rows))
    lines.append("")

    lines.extend(["## Score on the T3 subset", ""])
    lines.append(
        "Pooled WER (total edit operations ÷ total reference words) over the scored clips of the "
        "subset. RTF is transcription only; `load` is the one-off model load."
    )
    lines.append("")
    score_rows = []
    for result in results:
        summary = result["summary"]
        score_rows.append(
            (
                result["backend"]["id"],
                _pct(summary.get("wer_en")),
                _pct(summary.get("wer_ar")),
                _pct(summary.get("wer_all")),
                f"{summary['rtf_median']:.3f}" if summary.get("rtf_median") is not None else "—",
                f"{summary['load_s']:.2f} s" if summary.get("load_s") is not None else "—",
                f"{summary.get('scored_clips', 0)}/{summary.get('scored_clips', 0) + summary.get('unscored_clips', 0)}",
            )
        )
    lines.append(_table(("backend", "WER en", "WER ar", "WER all", "RTF p50", "load", "scored"), score_rows))
    lines.append("")

    lines.extend(["## Best backend per situation", ""])
    winners = _best_by_category(results)
    if winners:
        lines.append(
            _table(
                ("category", "lowest WER", "WER", "others"),
                [
                    (category, best, _pct(rate), others)
                    for category, best, rate, others in winners
                ],
            )
        )
        lines.append("")
        lines.extend(
            [
                "A category where every backend agrees to within a few tenths of a point is a category",
                "the metric can be trusted on; a category where they disagree wildly is one where the",
                "separator's WER delta would say more about the recogniser than about the separator.",
            ]
        )
    else:
        lines.append("No scored clips: nothing to compare.")
    lines.append("")

    caveat_rows = _caveat_rows(results)
    if caveat_rows:
        lines.extend(
            [
                "## Absolute WER that belongs to the clip, not the backend",
                "",
                "These clips are hard by construction. The harness scores a *delta* against the same",
                "input, so they remain usable — but read their absolute column from the right, and",
                "see `docs/reports/hard-clips-diagnosis.md` for the measurement that proves it.",
                "",
            ]
        )
        lines.append(
            _table(
                ("clip", *(result["backend"]["id"] for result in results), "why"),
                [
                    (
                        f"`{clip_id}`",
                        *(_pct(values.get(result["backend"]["id"])) for result in results),
                        caveat,
                    )
                    for clip_id, values, caveat in caveat_rows
                ],
            )
        )
        lines.append("")

    lines.extend(["## Not measured", ""])
    present = {result["backend"]["id"] for result in results}
    missing = [name for name in expected if name not in present]
    if missing:
        for name in missing:
            lines.append(f"- `{name}`: not run (no `eval/results/asr/{name}.json`)")
    for result in results:
        for row in result["clips"]:
            if "error" in row:
                lines.append(f"- `{row['id']}` on `{result['backend']['id']}`: {row['error']}")
    if not missing and not any("error" in row for result in results for row in result["clips"]):
        lines.append("Every backend ran, and every clip with a transcript was scored.")
    lines.append("")

    lines.extend(
        [
            "## Method and limits",
            "",
            "- Clips: the 12-clip T3 subset; only the 9 with transcripts are scored (the beds and",
            "  silences have nothing to transcribe).",
            "- Whole-clip decoding, no VAD, no chunking, language taken from the manifest.",
            "- RTF excludes model loading and excludes decoding the WAV, so it is comparable across",
            "  backends but not a product speed figure.",
            "- Peak RSS is per backend process, measured with `ru_maxrss`, so it includes the Python",
            "  runtime underneath each library.",
            "- These are *measurement* tools only (D-025). None of them ships in the app.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "python -m eval.asr_benchmark --all     # one process per backend",
            "python -m eval.asr_benchmark --report  # this file",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_report(path: Path = REPORT_PATH, *, directory: Path = RESULTS_DIR) -> Path:
    results = load_results(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(results), encoding="utf-8")
    return path


# -- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.asr_benchmark",
        description="Compare transcription backends on the evaluation clips (T3 step 3.0).",
    )
    parser.add_argument("--backend", choices=sorted(BUILDERS), help="one backend to score")
    parser.add_argument("--all", action="store_true", help="every backend, each in its own process")
    parser.add_argument("--report", action="store_true", help="render docs/reports/asr-backends.md")
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--data-dir")
    parser.add_argument("--clips", help="comma-separated ids (default: the T3 subset)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    clips = args.clips.split(",") if args.clips else None

    if args.report:
        try:
            path = write_report()
        except FetchError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(f"report: {path}")
        return 0

    if args.all:
        failures: list[str] = []
        for name in BUILDERS:
            command = [sys.executable, "-m", "eval.asr_benchmark", "--backend", name]
            if args.clips:
                command += ["--clips", args.clips]
            if args.limit:
                command += ["--limit", str(args.limit)]
            if args.manifest != str(MANIFEST_PATH):
                command += ["--manifest", args.manifest]
            print(f"== {name}", flush=True)
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                failures.append(name)
        if failures:
            print(f"backends that could not run: {', '.join(failures)}", file=sys.stderr)
            return 1
        return 0

    if not args.backend:
        build_parser().print_help()
        return 0

    manifest_path = Path(args.manifest)
    try:
        if not manifest_path.is_file():
            raise FetchError(f"no manifest at {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_dir = resolve_data_dir(args.data_dir)
        backend = build_backend(args.backend)
    except (FetchError, BackendError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    run_backend(
        backend,
        manifest=manifest,
        data_dir=data_dir,
        clips=clips,
        limit=args.limit,
        progress=None if args.quiet else (lambda line: print(line, flush=True)),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
