"""The Phase 1 quality report (T4 step 4.10): the work statement's section 4 table, measured.

This module turns three harness runs — one per sensitivity level — into `docs/reports/phase1-quality.md`.
It deliberately keeps two things apart:

* **what the harness measured**, which is whatever `ProductPipeline` produced on the clips present
  (it runs the same `voiceiso.chain.SampleChain` as `voiceiso run`);
* **what this machine could not measure**, which is said out loud: missing weights, missing audio,
  a missing ASR runtime, the phone-only targets (RTF and memory on the reference device), and the
  human blind-listening criterion.

A missing measurement is written as *not measured* with the reason, never as a zero or a dash that
reads like a pass. That matters most right now: the scaffold can run the whole path with fakes and
render the report, and the report still has to say that the real numbers do not exist yet.

Run it:

    python -m eval.phase1_quality --check                 # what is missing, no numbers
    python -m eval.phase1_quality --report docs/reports/phase1-quality.md
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from voiceiso.loudness import MAX_MATCH_BOOST_DB
from voiceiso.models.base import DEFAULT_CHUNK_MS
from voiceiso.models import registry
from voiceiso.presets import PRESET_ORDER

from .fetch import FetchError, resolve_data_dir
from .harness import CONFIG_NAME, RESULTS_ROOT, run_suite, write_results
from .pipeline import clip_path
from .product_pipeline import (
    ProductPipeline,
    StemCache,
    build_product_pipeline,
    replace_separator,
    separator_of,
)

MANIFEST_PATH = Path("eval/manifest.json")
REPORT_PATH = Path("docs/reports/phase1-quality.md")

#: The work statement's section 4 targets, in the units the report prints.
TARGETS = {
    "wer_delta_points": 3.0,
    "balanced_attenuation_db": 20.0,
    "strict_attenuation_db": 30.0,
    "rtf": 0.5,
    "peak_memory_mb": 500.0,
}

MUSIC_ONLY = "music-only"
SPEECH_ONLY = "speech-only"


@dataclass(frozen=True)
class Availability:
    """What this machine has, and the exact reason for everything it does not."""

    model: str
    model_reason: str | None
    data_reason: str | None
    asr_reason: str | None

    @property
    def ready(self) -> bool:
        """Enough to produce real separation numbers (WER is reported separately)."""
        return self.model_reason is None and self.data_reason is None

    def rows(self) -> list[tuple[str, str]]:
        return [
            (
                f"separator weights (`{self.model}`)",
                self.model_reason or "ready",
            ),
            ("evaluation audio (`eval/data`)", self.data_reason or "ready"),
            ("ASR for WER (`faster-whisper`)", self.asr_reason or "ready"),
        ]


def check_availability(
    manifest_path: str | Path = MANIFEST_PATH,
    data_dir: str | Path | None = None,
    model: str = "htdemucs",
) -> Availability:
    """Inspect weights, audio and the ASR runtime without running anything."""
    try:
        model_reason = registry.get(model).blocked_reason()
    except registry.UnknownModel as exc:
        model_reason = str(exc)

    data_reason: str | None = None
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        data_reason = f"no manifest at {manifest_file}; run `python -m eval.build_manifest`"
    else:
        try:
            clips = json.loads(manifest_file.read_text(encoding="utf-8")).get("clips") or []
            root = resolve_data_dir(data_dir)
            missing = [clip for clip in clips if not clip_path(clip, root).is_file()]
        except (OSError, json.JSONDecodeError, FetchError) as exc:
            data_reason = f"manifest cannot be read: {exc}"
        else:
            if missing:
                where = missing[0]["path"]
                data_reason = (
                    f"{len(missing)} of {len(clips)} clips missing (first: {where}); "
                    f"run `python -m eval.make_dataset`"
                )

    asr_reason = (
        None
        if importlib.util.find_spec("faster_whisper") is not None
        else "faster-whisper not installed (pip install -e '.[eval-wer]')"
    )
    return Availability(model=model, model_reason=model_reason, data_reason=data_reason, asr_reason=asr_reason)


def _peak_rss_mb() -> float | None:
    """Process peak RSS so far, in MB. Desktop information, not the phone number."""
    try:
        import resource
    except ImportError:  # pragma: no cover - not available on Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes; both are positive, and this harness runs on Linux.
    return round(peak / 1024.0, 1)


def evaluate(
    *,
    presets: Sequence[str] = PRESET_ORDER,
    manifest_path: str | Path = MANIFEST_PATH,
    data_dir: str | Path | None = None,
    separator_factory: Callable[[str], ProductPipeline] | None = None,
    model: str = "htdemucs",
    wer: bool = False,
    transcriber: Any | None = None,
    results_root: str | Path = RESULTS_ROOT,
    chunk_ms: float | None = None,
    clips: Sequence[str] | None = None,
    limit: int | None = None,
    resume: bool = True,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run the harness once per preset and return the three result payloads."""
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    root = resolve_data_dir(data_dir)
    if separator_factory is not None:
        factory = separator_factory
    elif chunk_ms is None:
        factory = lambda preset: build_product_pipeline(preset, model=model)  # noqa: E731
    else:
        factory = lambda preset: build_product_pipeline(  # noqa: E731
            preset, model=model, chunk_ms=chunk_ms
        )
    transcriber = transcriber if wer else None

    payloads: list[dict[str, Any]] = []
    # The presets differ in blend/gate only, so the separator's answer for a given chunk is the same
    # value three times over. Caching it is exact and saves two thirds of a run whose cost is
    # almost entirely the model (~7.7x realtime at the shipped 480 ms chunk).
    cache: StemCache | None = None
    for preset in presets:
        pipeline = factory(preset)
        if cache is None:
            cache = StemCache(separator_of(pipeline))
        replace_separator(pipeline, cache)
        out_dir = Path(results_root) / f"phase1-{pipeline.name}-v{pipeline.version}"
        out_dir.mkdir(parents=True, exist_ok=True)
        misses_before = cache.misses
        payload = run_suite(
                manifest,
                manifest_path=manifest_file,
                data_dir=root,
                pipeline=pipeline,
                out_dir=out_dir,
                transcriber=transcriber,
                wer=wer,
                resume=resume,
                clips=clips,
            limit=limit,
            progress=progress,
        )
        # A preset that only replayed cached stems did not pay for the separator, so its RTF is a
        # cache artefact, not a cost. Say so rather than printing a flattering 0.04.
        payload["stems_replayed"] = cache.misses == misses_before
        write_results(payload, out_dir)  # the flag is part of the evidence, not just this process
        payloads.append(payload)
    return payloads


def _mean(values: Sequence[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def summarise(payload: dict[str, Any]) -> dict[str, Any]:
    """One preset's section 4 numbers. `None` stays `None`: a missing clip is not a zero."""
    rows = payload.get("clips") or []
    music = [row for row in rows if row.get("category") == MUSIC_ONLY]
    speech = [row for row in rows if row.get("category") == SPEECH_ONLY]
    summary = payload.get("summary") or {}
    settings = (payload.get("config") or {}).get("pipeline_settings") or {}
    return {
        "preset": settings.get("preset") or payload.get("run_id", "unknown"),
        "chunk_ms": settings.get("chunk_ms"),
        "blend": settings.get("blend") or (settings.get("spec") or {}).get("blend"),
        "stems_replayed": bool(payload.get("stems_replayed")),
        "clips": len(rows),
        "music_attenuation_db": _mean([-float(row["level_change_db"]) for row in music]),
        "speech_change_db": _mean([float(row["level_change_db"]) for row in speech]),
        "wer_delta_points": summary.get("wer_delta_mean_points"),
        "wer_clips": summary.get("clips_scored_for_wer"),
        "rtf_median": summary.get("rtf_median"),
        "dropouts_total": summary.get("dropouts_total"),
        "length_mismatches": summary.get("length_mismatches"),
        # The run records its own peak; falling back to this process would report the renderer.
        "peak_rss_mb": payload.get("peak_rss_mb"),
    }


def _fmt(value: float | None, unit: str = "", digits: int = 1, *, signed: bool = False) -> str:
    """A number with its unit, or the honest absence of one."""
    if value is None:
        return "not measured"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return f"{text} {unit}".strip()


def _by_preset(summaries: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(summary["preset"]): summary for summary in summaries}


def _status_wer(levels: dict[str, dict[str, Any]]) -> str:
    values = [level["wer_delta_points"] for level in levels.values()]
    if any(value is None for value in values):
        return "not measured"
    worst = max(float(value) for value in values)
    return "met" if worst <= TARGETS["wer_delta_points"] else f"missed ({worst:+.1f} pt)"


def _blend_ceiling_db(level: dict[str, Any]) -> float | None:
    """The most attenuation a blend can produce: the untouched part of the bed remains.

    `blend` mixes the stem back over the original, so on a music-only clip the original's share
    (`1 - blend`) is still there and caps the level drop at `-20·log10(1 - blend)` — 9.1 dB at 0.65,
    16.5 dB at 0.85, unbounded at 1.0. When a target is missed, that is usually the reason, and it
    is arithmetic, not a model failing.
    """
    blend = level.get("blend")
    if blend is None or float(blend) >= 1.0:
        return None
    return round(-20.0 * math.log10(1.0 - float(blend)), 1)


def _status_attenuation(levels: dict[str, dict[str, Any]]) -> str:
    balanced = levels.get("balanced", {}).get("music_attenuation_db")
    strict = levels.get("strict", {}).get("music_attenuation_db")
    if balanced is None or strict is None:
        return "not measured"
    if balanced >= TARGETS["balanced_attenuation_db"] and strict >= TARGETS["strict_attenuation_db"]:
        return "met"
    text = f"missed (balanced {balanced:.1f} dB vs 20, strict {strict:.1f} dB vs 30"
    ceiling = _blend_ceiling_db(levels.get("balanced", {}))
    if ceiling is not None and balanced < TARGETS["balanced_attenuation_db"]:
        text += f"; balanced's {float(levels['balanced']['blend']):g} blend leaves {ceiling:g} dB as its ceiling"
    return text + ")"


def render(
    summaries: Sequence[dict[str, Any]],
    availability: Availability,
    *,
    presets: Sequence[str] = PRESET_ORDER,
    results_root: str | Path = RESULTS_ROOT,
) -> str:
    """The committed report. Deterministic: no timestamps, so two renders can be compared."""
    levels = _by_preset(summaries)

    own_rtf = {
        preset: (levels.get(preset) or {}).get("rtf_median") for preset in (presets or levels)
    }
    rtf_values = [value for value in own_rtf.values() if value]
    # The separator, its chunk and the files are the same at every preset, so the cost is one number.
    # A preset whose own timing is a fraction of the others' replayed cached stems instead of running
    # the model, and reporting its dictionary lookup as "our RTF" would be a flattering lie.
    separator_rtf = max(rtf_values) if rtf_values else None
    replayed = separator_rtf is not None and any(
        value is not None and value < 0.25 * separator_rtf for value in rtf_values
    )

    def measured_rtf(preset: str) -> float | None:
        """The separator's RTF, the same number for every preset (see the note under the table)."""
        if separator_rtf is None:
            return None
        return own_rtf.get(preset) if not replayed else separator_rtf
    runs = len(summaries)
    measured = bool(summaries) and availability.ready
    if runs:
        sensitivity = len({str(summary["preset"]) for summary in summaries})
        provenance = (
            f"Generated from {runs} harness run{'s' if runs != 1 else ''} over `eval/manifest.json` "
            f"({sensitivity} sensitivity level{'s' if sensitivity != 1 else ''}), with "
            "`ProductPipeline`, which runs the same `SampleChain` as `voiceiso run`."
        )
        results_note = (
            f"Per-preset results stay under `{results_root}/phase1-product-<preset>-v1/"
            f"{CONFIG_NAME}`, so a number in this file can be traced back to its run config."
        )
    else:
        provenance = (
            "No harness run produced this report: it was rendered from an availability check "
            "(`--check`), so every measured cell below is absent on purpose, not a zero."
        )
        results_note = (
            f"Once it is run, per-preset results will stay under `{results_root}/"
            f"phase1-product-<preset>-v1/{CONFIG_NAME}`, so a number in this file can be traced "
            "back to its run config."
        )
    lines: list[str] = [
        "<!-- Generated by `python -m eval.phase1_quality`; committed as evidence, do not edit by hand. -->",
        "",
        "# Phase 1 quality report",
        "",
        (
            "**Status: measured on this machine.**"
            if measured
            else "**Status: scaffold — section 4 targets not measured yet.**"
        ),
        "",
        provenance,
        "",
        "## Availability",
        "",
        "| what | state |",
        "| --- | --- |",
    ]
    for what, state in availability.rows():
        lines.append(f"| {what} | {state} |")

    lines += [
        "",
        "## Section 4 targets",
        "",
        "| target | required | gentle | balanced | strict | status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    def cell(preset: str, key: str, unit: str = "", digits: int = 1, *, signed: bool = False) -> str:
        level = levels.get(preset)
        if level is None:
            return "not measured"
        return _fmt(level[key], unit, digits, signed=signed)

    lines.append(
        "| WER delta | ≤ 3 pt | "
        + " | ".join(cell(preset, "wer_delta_points", "pt", 2, signed=True) for preset in presets)
        + f" | {_status_wer(levels) if levels else 'not measured'} |"
    )
    lines.append(
        "| music attenuation | Balanced ≥ 20 dB, Strict ≥ 30 dB | "
        + " | ".join(cell(preset, "music_attenuation_db", "dB") for preset in presets)
        + f" | {_status_attenuation(levels) if levels else 'not measured'} |"
    )
    lines.append(
        "| speech preservation | ~0 dB, no clipping | "
        + " | ".join(cell(preset, "speech_change_db", "dB", signed=True) for preset in presets)
        + " | not a gate (informational) |"
    )
    lines.append(
        "| RTF (desktop) | ≤ 0.5 on the reference phone | "
        + " | ".join(_fmt(measured_rtf(preset), "", 3) for preset in presets)
        + " | not measured on device |"
    )
    lines.append(
        "| peak memory (desktop process) | < 500 MB on device | "
        + " | ".join(
            "not measured" if levels.get(preset, {}).get("peak_rss_mb") is None
            else f"{levels[preset]['peak_rss_mb']:.1f} MB"
            for preset in presets
        )
        + " | not measured on device |"
    )

    chunks = sorted({level["chunk_ms"] for level in levels.values() if level.get("chunk_ms")})
    chunk_note = (
        f"Model chunk: {', '.join(f'{value:g} ms' for value in chunks)} of audio per separator call. "
        "A neural model pads every call to its own segment, so this is a cost and quality variable, "
        "not a detail (D-027).\n\n"
        if chunks
        else ""
    )
    if chunks and any(float(value) != float(DEFAULT_CHUNK_MS) for value in chunks):
        chunk_note += (
            f"Measured with a non-default model chunk: `voiceiso run` uses {DEFAULT_CHUNK_MS:g} ms, "
            "which makes htdemucs pad every half second to its 7.8 s transformer segment (measured "
            "at ~7.7x realtime there, versus ~1.2x here); the CLI reaches this configuration with "
            "`--chunk-ms`.\n\n"
        )
    if replayed:
        chunk_note += (
            "RTF is the separator's cost, measured on the preset that ran it and shown for every "
            "preset: the harness replays byte-identical stems across presets (exact, but a dictionary "
            "lookup), so a replayed preset's own timing is not a cost and is not reported as one.\n\n"
        )
    lines += [
        "",
        "## Per preset",
        "",
        chunk_note,
        "`music attenuation` is the mean level drop on `music-only` clips (positive = quieter), "
        "measured on the file a listener receives. The delivery's level match may boost at most "
        f"{MAX_MATCH_BOOST_DB:g} dB and may cut freely (D-029), so the separator's own removal can "
        "be up to that much larger than the number printed here; "
        "`speech change` is the mean level change on `speech-only` clips, where the target is ~0 dB. "
        "`WER Δ` is in points, positive = worse. Rows that are absent from the manifest are not in the mean.",
        "",
        "| preset | clips | music attenuation | speech change | WER Δ (clips) | RTF p50 | dropouts | length mismatches |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for preset in presets:
        level = levels.get(preset)
        if level is None:
            lines.append(f"| {preset} | not measured | not measured | not measured | not measured | not measured | not measured | not measured |")
            continue
        wer = (
            "not measured"
            if level["wer_delta_points"] is None
            else f"{level['wer_delta_points']:+.2f} ({level['wer_clips']})"
        )
        lines.append(
            f"| {preset} | {level['clips']} | {_fmt(level['music_attenuation_db'], 'dB')} | "
            f"{_fmt(level['speech_change_db'], 'dB')} | {wer} | "
            f"{_fmt(measured_rtf(preset), '', 3)} | {level['dropouts_total']} | "
            f"{level['length_mismatches']} |"
        )

    lines += [
        "",
        "## Not measured, and why",
        "",
    ]
    reasons: list[str] = []
    if availability.model_reason:
        reasons.append(f"- separator weights unavailable: {availability.model_reason}")
    if availability.data_reason:
        reasons.append(f"- evaluation audio unavailable: {availability.data_reason}")
    if availability.asr_reason:
        reasons.append(f"- WER: {availability.asr_reason}")
    if measured and all(level.get("peak_rss_mb") is None for level in levels.values()):
        reasons.append(
            "- peak memory: these results do not carry the run process's own peak RSS (the harness "
            "records it from now on), so no desktop figure is printed instead of borrowing this "
            "rendering process's — and the section 4 number is the phone's, which T5/T6 measure."
        )
    if measured:
        reasons.append(
            "- dropouts are the detector's count of level gaps on speech-bearing clips; it also "
            "fires on music-only passages inside a clip, so the count is not proof of audible cuts "
            "(D-028) and the blind listening pass that would settle it has not been run."
        )
    reasons += [
        "- RTF and peak memory: the section 4 numbers are for the reference phone; desktop values "
        "above are informational only (T5 measures the device).",
        "- the 90 % blind-listening criterion is human and has not been run; this report does not "
        "claim it.",
        "- A/B pairs for listening come from `voiceiso compare original cleaned -o ab.wav`.",
    ]
    lines += reasons
    lines += [
        "",
        "## How to produce the real numbers",
        "",
    ]
    if measured:
        lines += [
            "The three levels are re-run and this report regenerated with:",
            "",
            "```",
            "python -m eval.phase1_quality --chunk-ms 7800 --report docs/reports/phase1-quality.md",
            "```",
            "",
            "Drop `--chunk-ms` for the pipeline's 480 ms default (see the chunk note above for what "
            "that costs), and pass `--no-resume` to ignore per-clip results already on disk.",
        ]
    else:
        lines += [
            "1. Put the separator's weights in `models/` (see `docs/reports/model-licenses.md` for "
            "the files and their digests).",
            "2. Build the evaluation audio: `python -m eval.make_dataset`.",
            "3. Install the ASR runtime for WER: `pip install -e '.[eval-wer]'`.",
            "4. Run the three levels and regenerate this report:",
            "",
            "```",
            "python -m eval.phase1_quality --report docs/reports/phase1-quality.md",
            "```",
        ]
    lines += ["", results_note, ""]
    return "\n".join(lines)


def write_report(markdown: str, path: str | Path = REPORT_PATH) -> Path:
    """Write the report atomically, so a failed render never leaves half a document."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(markdown, encoding="utf-8")
    temporary.replace(destination)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.phase1_quality",
        description="Run the T4 chain at all three sensitivity levels and write the section 4 report.",
    )
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--data-dir", help="override the data directory holding the audio")
    parser.add_argument("--model", default="htdemucs", help="registry separator to evaluate")
    parser.add_argument(
        "--chunk-ms",
        type=float,
        default=None,
        help=(
            "audio per model call (default: the pipeline's 480 ms). A neural model pads every call "
            "to its own segment, so 7800 measures htdemucs's native window (D-027)"
        ),
    )
    parser.add_argument("--clips", help="comma-separated clip ids (default: the whole manifest)")
    parser.add_argument("--limit", type=int, help="score at most N clips per preset")
    parser.add_argument("--results-root", default=str(RESULTS_ROOT))
    parser.add_argument("--report", help=f"write the report here (default: {REPORT_PATH})")
    parser.add_argument(
        "--check", action="store_true", help="print what is missing and write the scaffold report"
    )
    parser.add_argument("--no-wer", action="store_true", help="skip transcription (no WER)")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    availability = check_availability(args.manifest, args.data_dir, args.model)

    if args.check or not availability.ready:
        report = render([], availability, results_root=args.results_root)
        if args.report:
            write_report(report, args.report)
        if not args.quiet:
            print(report)
            if not availability.ready:
                print("phase 1 quality: not measured (see the reasons above)", file=sys.stderr)
        return 0 if args.check else 1

    from .asr import Transcriber

    transcriber = None
    if not args.no_wer and availability.asr_reason is None:
        transcriber = Transcriber()

    try:
        payloads = evaluate(
            manifest_path=args.manifest,
            data_dir=args.data_dir,
            model=args.model,
            chunk_ms=args.chunk_ms,
            wer=transcriber is not None,
            transcriber=transcriber,
            results_root=args.results_root,
            clips=args.clips.split(",") if args.clips else None,
            limit=args.limit,
            progress=None if args.quiet else (lambda line: print(line, flush=True)),
        )
    except (FetchError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    report = render([summarise(payload) for payload in payloads], availability, results_root=args.results_root)
    if args.report:
        destination = write_report(report, args.report)
        if not args.quiet:
            print(f"report: {destination}")
    else:
        print(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
