"""T3 step 3.6: score every separator on the same stratified subset, then write one report.

`python -m eval.model_benchmark` runs each candidate through the T2 harness on the 12-clip subset
(both languages, every category, both controls), records the run's peak RSS next to the metrics,
and merges the per-candidate `results.json` files into `docs/reports/benchmark.md`.

Nothing about *measuring* is reinvented here: WER delta, attenuation, dropouts, discontinuities and
RTF all come from `eval.harness`. This module adds the three things a model comparison needs on top:

* **the same clips for everyone** — `SUBSET` is fixed in code, so no candidate is quietly scored on
  an easier set, and each report row names the clips that produced it;
* **the chunking decision is explicit** — D-027: the DSP baseline runs at the product's 480 ms,
  the neural models at the 7.8 s segment they were trained on, and the report prints which is which
  instead of implying a comparison across chunk sizes;
* **one ranking rule, stated before the numbers are read** — see `rank_candidates`.

The report is generated, never hand-edited, so a re-run cannot leave a stale number behind.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from . import harness
from .fetch import resolve_data_dir
from .model_pipeline import build_pipeline
from .schema import CATEGORY_LIST

MANIFEST_PATH = Path("eval/manifest.json")
RESULTS_ROOT = Path("eval/results/models")
#: The winner's full-50 run is kept apart so the subset table stays comparable.
FULL_RESULTS_ROOT = Path("eval/results/models-full")
REPORT_PATH = Path("docs/reports/benchmark.md")

#: The stratified subset agreed in the T3 plan: every category, both languages, both controls.
SUBSET: tuple[str, ...] = (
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

#: D-027: neural models at their native segment; the DSP baseline at the product chunk.
CHUNK_MS: dict[str, float] = {
    "dsp-baseline": 480.0,
    "htdemucs": 7_800.0,
    "mdx-extra": 7_800.0,
}

#: A candidate that removes less than this on music-only clips is not a separator at all, and
#: "it preserves speech" would only mean it did nothing. Stated here so the ranking is checkable.
MIN_ATTENUATION_DB = 6.0


def chunk_for(name: str) -> float:
    return CHUNK_MS.get(name, 480.0)


# -- running one candidate ---------------------------------------------------


def run_candidate(
    name: str,
    *,
    manifest: dict[str, Any],
    data_dir: Path,
    clips: Sequence[str],
    out_root: Path,
    resume: bool = True,
    transcriber: harness.Transcriber | None = None,
) -> dict[str, Any]:
    """Score one candidate over the subset and write its `results.json` with run metadata."""
    pipeline = build_pipeline(name, chunk_ms=chunk_for(name))
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"== {name} (chunk {chunk_for(name):g} ms) -> {out_dir}", flush=True)
    payload = harness.run_suite(
        manifest,
        manifest_path=MANIFEST_PATH,
        data_dir=data_dir,
        pipeline=pipeline,
        out_dir=out_dir,
        transcriber=transcriber,
        wer=transcriber is not None,
        resume=resume,
        clips=list(clips),
    )
    payload["chunk_ms"] = chunk_for(name)
    payload["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    from voiceiso.models.registry import describe

    payload["model"] = describe(name)
    path = out_dir / harness.CONFIG_NAME
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def collect(out_root: Path, names: Sequence[str]) -> list[dict[str, Any]]:
    """Load the candidate payloads that exist, newest run per candidate."""
    payloads = []
    for name in names:
        path = out_root / name / harness.CONFIG_NAME
        if not path.is_file():
            print(f"warning: {name} has no results at {path}", file=sys.stderr)
            continue
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    if not payloads:
        raise SystemExit(f"no results under {out_root}; run without --report-only first")
    return payloads


# -- aggregation -------------------------------------------------------------


def _mean(values: Sequence[float]) -> float | None:
    return round(float(np.mean(values)), 2) if len(values) else None


def _wer(row: dict[str, Any]) -> float | None:
    block = row.get("wer")
    if isinstance(block, dict) and "wer_delta_points" in block:
        return float(block["wer_delta_points"])
    return None


def _rows(payload: dict[str, Any], category: str | None = None) -> list[dict[str, Any]]:
    rows = payload["clips"]
    if category is None:
        return list(rows)
    return [row for row in rows if row["category"] == category]


def _wer_delta(rows: Sequence[dict[str, Any]], language: str | None = None) -> float | None:
    values = [
        _wer(row) for row in rows if _wer(row) is not None and (language is None or row["language"] == language)
    ]
    return _mean([value for value in values if value is not None])


def _level_change(rows: Sequence[dict[str, Any]]) -> float | None:
    return _mean([float(row["level_change_db"]) for row in rows])


#: Categories whose clips contain speech: a hole here is a cut in somebody talking. On a
#: music-only clip a "dropout" is the separator doing its job, and counting it as an artifact would
#: reward a model for removing nothing.
SPEECH_CATEGORIES = frozenset(category.name for category in CATEGORY_LIST if category.has_speech)


def _dropouts(payload: dict[str, Any], categories: frozenset[str] | None = None) -> int:
    return sum(
        int(row["artifacts"]["dropouts"])
        for row in payload["clips"]
        if categories is None or row["category"] in categories
    )


def _discontinuities(payload: dict[str, Any], categories: frozenset[str] | None = None) -> int:
    return sum(
        int(row["artifacts"]["discontinuities"])
        for row in payload["clips"]
        if categories is None or row["category"] in categories
    )


def candidate_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """One row of the headline table, computed from the per-clip rows (nothing re-measured)."""
    rows = payload["clips"]
    music = _rows(payload, "music-only")
    speech_only = _rows(payload, "speech-only")
    level_music = _level_change(music)
    per_language = [_wer_delta(rows, language) for language in ("en", "ar")]
    known = [value for value in per_language if value is not None]
    return {
        "id": payload["model"]["id"],
        "family": payload["model"]["name"],
        "chunk_ms": payload.get("chunk_ms"),
        "wer_delta_en": per_language[0],
        "wer_delta_ar": per_language[1],
        "wer_delta_all": _wer_delta(rows),
        # Ranking uses the worse of the two languages, never the pooled mean: a candidate that is
        # excellent in English and useless in Arabic must not average its way to first place (D-025).
        "wer_delta_worst": max(known) if known else None,
        "clips_scored": sum(1 for row in rows if _wer(row) is not None),
        "music_attenuation_db": None if level_music is None else round(-level_music, 2),
        "speech_preservation_db": _level_change(speech_only),
        "speech_dropouts": _dropouts(payload, SPEECH_CATEGORIES),
        "dropouts": _dropouts(payload),
        "discontinuities": _discontinuities(payload, SPEECH_CATEGORIES),
        "length_mismatches": payload["summary"]["length_mismatches"],
        "rtf_median": payload["summary"]["rtf_median"],
        "audio_minutes": payload["summary"]["audio_minutes"],
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "weights_mb": round(
            sum(item["bytes"] or 0 for item in payload["model"]["weights_files"]) / 1e6, 1
        ),
        "license": payload["model"]["license"]["verdict"],
    }


def rank_candidates(summaries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order the candidates by the work statement's priorities, in order.

    1. speech clarity — mean WER delta over the scored clips (lower is better);
    2. no cuts — dropouts then introduced discontinuities (fewer is better);
    3. music removal — attenuation on music-only clips (higher is better);
    4. speed — median RTF (lower is better).

    A candidate that removes less than `MIN_ATTENUATION_DB` is ranked last regardless of its WER:
    it is not isolating anything, and the work statement's first two priorities only mean something
    for something that removes music at all.
    """

    def key(summary: dict[str, Any]) -> tuple:
        attenuation = summary["music_attenuation_db"]
        eligible = attenuation is not None and attenuation >= MIN_ATTENUATION_DB
        return (
            0 if eligible else 1,
            summary["wer_delta_worst"] if summary["wer_delta_worst"] is not None else 999.0,
            summary["speech_dropouts"],
            summary["discontinuities"],
            -(attenuation if attenuation is not None else 0.0),
            summary["rtf_median"] if summary["rtf_median"] is not None else 999.0,
        )

    return sorted(summaries, key=key)


# -- rendering ---------------------------------------------------------------


def _num(value: Any, unit: str = "", digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return f"{text} {unit}".strip()


def render(
    payloads: Sequence[dict[str, Any]],
    *,
    report_path: Path,
    full_payloads: Sequence[dict[str, Any]] = (),
) -> str:
    summaries = [candidate_summary(payload) for payload in payloads]
    ranked = rank_candidates(summaries)
    winner = ranked[0]
    first = payloads[0]
    requested = list(first.get("clips_requested") or [])
    categories = [category.name for category in CATEGORY_LIST if any(
        row["category"] == category.name for row in first["clips"]
    )]

    lines: list[str] = []
    lines.append("# Model benchmark — subset\n")
    lines.append(
        "Generated by `python -m eval.model_benchmark --report`. Do not edit by hand: every number "
        "here is read from `eval/results/models/<candidate>/results.json`.\n"
    )
    lines.append(
        f"**Subset ({len(requested)} clips, {first['summary']['audio_minutes']:.2f} min of audio):** "
        + ", ".join(f"`{clip}`" for clip in requested)
        + ".\n"
    )
    lines.append("**How it was measured**\n")
    lines.append(
        f"* harness: `eval.harness` (T2), WER backend `{first['config']['asr']}` (D-025), "
        "fed both the input and the separated output, scored against the same transcript;"
    )
    lines.append(
        "* WER is reported **per language** and as a *delta* against the same clip's input — "
        "never as a pooled absolute number (D-025, D-026);"
    )
    lines.append(
        "* chunking follows **D-027**: the DSP baseline at the product's 480 ms, the neural models "
        "at the 7.8 s segment they were trained on. Rows with different chunk sizes are not "
        "compared as if the chunk were free;"
    )
    lines.append(
        f"* ranking rule, fixed before reading the numbers: candidates are eligible only if they "
        f"remove ≥ {MIN_ATTENUATION_DB:g} dB on music-only clips, then ordered by the **worse of the "
        "two language WER deltas** (speech clarity, never the pooled mean), dropouts on speech-bearing "
        "clips, introduced discontinuities on those clips, music attenuation, median RTF;"
    )
    lines.append(
        "* dropouts are counted on **speech-bearing clips only**: on a music-only clip a hole is the "
        "separator doing its job, not a cut in speech;"
    )
    lines.append(
        "* peak RSS is the whole process, which also holds the faster-whisper backend (~1.6 GB) "
        "resident, so compare the columns with each other rather than reading them as model size;\n"
    )

    lines.append("## Headline\n")
    lines.append(
        "| candidate | chunk | WER Δ en | WER Δ ar | music removed | speech preserved | speech dropouts | discontinuities | RTF median | peak RSS | weights | licence |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for summary in summaries:
        lines.append(
            "| `{id}` | {chunk:g} ms | {en} | {ar} | {att} | {pres} | {drop} | {disc} | {rtf} | {rss} | {weights} | {license} |".format(
                id=summary["id"],
                chunk=summary["chunk_ms"],
                en=_num(summary["wer_delta_en"], "pt", signed=True),
                ar=_num(summary["wer_delta_ar"], "pt", signed=True),
                att=_num(summary["music_attenuation_db"], "dB", signed=True),
                pres=_num(summary["speech_preservation_db"], "dB", signed=True),
                drop=summary["speech_dropouts"],
                disc=summary["discontinuities"],
                rtf=_num(summary["rtf_median"], "", 3),
                rss=_num(summary["peak_rss_mb"], "MB", 0),
                weights=_num(summary["weights_mb"], "MB", 1),
                license=summary["license"],
            )
        )
    lines.append("")
    lines.append(
        "A WER delta of `+0.00 pt` means the separator did not change what the recogniser heard; "
        "a positive number is clarity lost. `music removed` is the mean level drop on music-only "
        "clips (higher is better); `speech preserved` is the level change on speech-only clips "
        "(closer to 0 dB is better).\n"
    )

    lines.append("## Per category\n")
    lines.append("Mean level change and WER delta per category, per candidate.\n")
    lines.append("| category | candidate | level Δ | WER Δ | dropouts |")
    lines.append("| --- | --- | --- | --- | --- |")
    for category in categories:
        for payload in payloads:
            rows = _rows(payload, category)
            if not rows:
                continue
            name = payload["model"]["id"]
            dropouts = sum(int(row["artifacts"]["dropouts"]) for row in rows)
            lines.append(
                f"| {category} | `{name}` | {_num(_level_change(rows), 'dB', signed=True)} | "
                f"{_num(_wer_delta(rows), 'pt', signed=True)} | {dropouts} |"
            )
    lines.append("")

    lines.append(
        "`dropouts` in this table counts every clip, so the music-only rows show the removal "
        "itself (a hole where the bed was); the headline column counts speech-bearing clips only.\n"
    )

    lines.append("## Per clip WER delta\n")
    lines.append("Where the mean comes from. A dash is a clip with no transcript (music, silence).\n")
    header = "| clip | category | " + " | ".join(f"`{payload['model']['id']}`" for payload in payloads) + " |"
    lines.append(header)
    lines.append("| --- | --- | " + " | ".join("---" for _ in payloads) + " |")
    by_candidate = {
        payload["model"]["id"]: {row["id"]: row for row in payload["clips"]} for payload in payloads
    }
    for clip_id in requested:
        first_row = next(
            (rows[clip_id] for rows in by_candidate.values() if clip_id in rows), None
        )
        if first_row is None:
            continue
        cells = []
        for payload in payloads:
            row = by_candidate[payload["model"]["id"]].get(clip_id)
            cells.append(_num(_wer(row) if row else None, "pt", signed=True))
        lines.append(
            f"| `{clip_id}` | {first_row['category']} | " + " | ".join(cells) + " |"
        )
    lines.append("")

    lines.append("## Verdict\n")
    lines.append(
        f"**`{winner['id']}` ranks first** under the stated rule: worse-language WER delta "
        f"{_num(winner['wer_delta_worst'], 'pt', signed=True)}, music removed "
        f"{_num(winner['music_attenuation_db'], 'dB', signed=True)}, "
        f"{winner['speech_dropouts']} speech dropout(s), median RTF "
        f"{_num(winner['rtf_median'], '', 3)}, {_num(winner['weights_mb'], 'MB', 1)} of weights.\n"
    )
    for summary in ranked[1:]:
        lines.append(
            f"* `{summary['id']}` — worse-language WER Δ "
            f"{_num(summary['wer_delta_worst'], 'pt', signed=True)}, music removed "
            f"{_num(summary['music_attenuation_db'], 'dB', signed=True)}, "
            f"{summary['speech_dropouts']} speech dropout(s), RTF "
            f"{_num(summary['rtf_median'], '', 3)}, weights "
            f"{_num(summary['weights_mb'], 'MB', 1)}."
        )
    lines.append("")
    winner_payload = next(payload for payload in payloads if payload["model"]["id"] == winner["id"])
    holes: dict[str, int] = {}
    for row in winner_payload["clips"]:
        if row["category"] in SPEECH_CATEGORIES and int(row["artifacts"]["dropouts"]):
            holes[row["category"]] = holes.get(row["category"], 0) + int(row["artifacts"]["dropouts"])
    if holes:
        lines.append(
            f"Its speech dropouts fall in: "
            + ", ".join(f"{category} {count}" for category, count in sorted(holes.items()))
            + " — that is where the next listening pass should start.\n"
        )
    lines.append(
        "Read the trade-off, not just the order: the work statement puts speech clarity first, then "
        "no cuts, then music removal. A candidate that removes more music but costs clarity or "
        "opens holes while somebody is talking is the wrong product choice however good its "
        "attenuation column looks."
    )
    lines.append("")

    if full_payloads:
        lines.append("## Full set (all clips with a speech track)\n")
        lines.append(
            "The winner re-run on every clip in the manifest, so the subset table above is not the "
            "only evidence. Same harness, same chunking, same backend.\n"
        )
        lines.append(
            "| candidate | clips | WER Δ en | WER Δ ar | music removed | speech preserved | speech dropouts | RTF median | weights |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for payload in full_payloads:
            summary = candidate_summary(payload)
            lines.append(
                f"| `{summary['id']}` | {payload['summary']['clips']} | "
                f"{_num(summary['wer_delta_en'], 'pt', signed=True)} | "
                f"{_num(summary['wer_delta_ar'], 'pt', signed=True)} | "
                f"{_num(summary['music_attenuation_db'], 'dB', signed=True)} | "
                f"{_num(summary['speech_preservation_db'], 'dB', signed=True)} | "
                f"{summary['speech_dropouts']} | {_num(summary['rtf_median'], '', 3)} | "
                f"{_num(summary['weights_mb'], 'MB', 1)} |"
            )
        lines.append("")
        lines.append("| category | clips | level Δ | WER Δ | dropouts |")
        lines.append("| --- | --- | --- | --- | --- |")
        for payload in full_payloads:
            for category in [
                item.name for item in CATEGORY_LIST if any(
                    row["category"] == item.name for row in payload["clips"]
                )
            ]:
                rows = _rows(payload, category)
                lines.append(
                    f"| {category} `{payload['model']['id']}` | {len(rows)} | "
                    f"{_num(_level_change(rows), 'dB', signed=True)} | "
                    f"{_num(_wer_delta(rows), 'pt', signed=True)} | "
                    f"{sum(int(row['artifacts']['dropouts']) for row in rows)} |"
                )
        lines.append("")

    lines.append("## What these numbers do not say\n")
    lines.append(
        "* **No listening test.** Everything here is a proxy: WER for clarity, level and frame "
        "statistics for removal and cuts. The blind A/B bundle for a human review is T7's job, and "
        "no claim about how a clip *sounds* is made from these rows."
    )
    lines.append(
        f"* **Subset only.** {first['summary']['clips']} clips, "
        f"{first['summary']['audio_minutes']:.2f} min of audio per candidate: enough to rank, not "
        "enough to certify. The winner's full-set run belongs with the recommendation that follows "
        "the subset (step 3.6's second half)."
    )
    lines.append(
        "* **Two absolute-WER clips are hard inputs by construction** — `conv-en-01` (two speakers "
        "in one channel) and `inst-ar-01` (bed at 0 dB SNR); see `docs/reports/hard-clips-diagnosis.md`. "
        "They are kept because they are the hardest conditions, and the columns above are deltas."
    )
    lines.append(
        "* **A dropout is a level hole, not a proof of a cut.** The detector flags frames whose input "
        "was above the voiced floor and whose output dropped by 30 dB or more; on clips with a "
        "continuous music bed it also counts passages where only the bed was playing. Read the "
        "per-category rows with that in mind, and treat a listening pass as the next step, not an "
        "optional one."
    )
    lines.append(
        "* **Research-only weights.** C1 and C4 are benchmark instruments, not shippable artefacts "
        "(D-002). Their verdicts are recorded in the registry; the full audit with quotes is step "
        "3.5 (`docs/reports/model-licenses.md`)."
    )
    lines.append(
        "* **RTF is desktop CPU**, not a phone. A model that wins on clarity can still be too heavy "
        "for the product; that is what the T6 device run decides."
    )
    lines.append("")

    lines.append("## Reproduce\n")
    lines.append("```")
    lines.append("python -m eval.model_benchmark                 # run every candidate on the subset")
    lines.append("python -m eval.model_benchmark --report-only   # re-render this file")
    lines.append("```\n")
    lines.append(
        f"Host: {platform.platform()} · Python {platform.python_version()} · "
        f"generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from runs "
        + ", ".join(f"`{payload['run_id']}`" for payload in payloads)
        + ".\n"
    )
    text = "\n".join(lines)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    return text


# -- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.model_benchmark",
        description="Score registered separators on the T3 subset and write the benchmark report.",
    )
    parser.add_argument("--candidates", help=f"comma-separated ids (default: {', '.join(CHUNK_MS)})")
    parser.add_argument("--clips", help="override the subset (comma-separated clip ids)")
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--data-dir")
    parser.add_argument("--out", default=str(RESULTS_ROOT), help="results root")
    parser.add_argument("--report", default=str(REPORT_PATH))
    parser.add_argument(
        "--full",
        action="store_true",
        help=f"also run the named candidates on every manifest clip -> {FULL_RESULTS_ROOT}",
    )
    parser.add_argument("--full-out", default=str(FULL_RESULTS_ROOT))
    parser.add_argument("--report-only", action="store_true", help="re-render from existing results")
    parser.add_argument("--no-wer", action="store_true", help="skip transcription (no WER columns)")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--model", default=None, help="Whisper size (default: the harness default)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    names = args.candidates.split(",") if args.candidates else list(CHUNK_MS)
    clips = args.clips.split(",") if args.clips else list(SUBSET)
    out_root = Path(args.out)

    if not args.report_only:
        manifest_path = Path(args.manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_dir = resolve_data_dir(args.data_dir)
        transcriber = None
        if not args.no_wer:
            from .asr import DEFAULT_COMPUTE_TYPE, DEFAULT_MODEL, Transcriber

            transcriber = Transcriber(args.model or DEFAULT_MODEL, compute_type=DEFAULT_COMPUTE_TYPE)
        for name in names:
            run_candidate(
                name,
                manifest=manifest,
                data_dir=data_dir,
                clips=clips,
                out_root=out_root,
                resume=not args.no_resume,
                transcriber=transcriber,
            )
            if args.full:
                # `clips=None` means the whole manifest; run_suite orders it as the manifest does.
                run_candidate(
                    name,
                    manifest=manifest,
                    data_dir=data_dir,
                    clips=[clip["id"] for clip in manifest["clips"]],
                    out_root=Path(args.full_out),
                    resume=not args.no_resume,
                    transcriber=transcriber,
                )

    payloads = collect(out_root, names)
    full_payloads = collect(Path(args.full_out), names) if Path(args.full_out).is_dir() else []
    render(payloads, report_path=Path(args.report), full_payloads=full_payloads)
    print(f"report: {args.report}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
