"""The evaluation harness: one command → per-clip results, a table, and A/B audio (T2).

`python -m eval.harness --manifest eval/manifest.json --pipeline passthrough` scores every clip in
the manifest and writes `eval/results/<run-id>/`. Nothing in here decides whether a separator is
good; it produces the numbers the work statement's gates are stated in, with the run's exact
configuration attached so the numbers can be reproduced or challenged later.

Three properties are deliberate:

* **Length is checked, not assumed.** Every metric downstream (dropouts, WER on a transcript) needs
  the output to line up with the input, so a pipeline that changes the sample count is reported as
  a failure for that clip rather than scored against a shifted timeline.
* **Missing measurements are null, never zero.** A clip with no transcript, a language the ASR
  cannot handle, an artifact proxy that could not be computed — each is `null` with a reason, and
  the report lists them. A zero would be read as "measured, and perfect".
* **Runs are resumable.** A full-manifest pass with Whisper is ~90 minutes on this machine, longer
  than any shell here, so each clip's result is cached under `cache/` keyed by the input's hash and
  the run config; `--resume` picks up where an interrupted run stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .asr import AsrError, Transcriber, wer_delta_points
from .fetch import FetchError, resolve_data_dir
from .metrics import analyse, rtf
from .pipeline import (
    GainSeparator,
    MuteSeparator,
    Passthrough,
    Pipeline,
    audio_sha256,
    clip_path,
    load_clip,
    pipeline_id,
)
from .schema import CATEGORY_LIST

MANIFEST_PATH = Path("eval/manifest.json")
RESULTS_ROOT = Path("eval/results")
CONFIG_NAME = "results.json"
CACHE_DIRNAME = "cache"
SPOKEN_LANGUAGES = ("en", "ar")


# -- run identity ------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_sha() -> str | None:
    """The commit the numbers were produced from, when this is a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - depends on the machine
        return None
    return result.stdout.strip() or None if result.returncode == 0 else None


def build_config(
    *,
    manifest_path: Path,
    pipeline: Pipeline,
    transcriber: Transcriber | None,
    wer: bool,
) -> dict[str, Any]:
    """Everything that changes a number, recorded with the numbers."""
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "pipeline": pipeline.name,
        "pipeline_version": pipeline.version,
        "pipeline_settings": {
            key: value for key, value in vars(pipeline).items() if not key.startswith("_")
        },
        "asr": transcriber.id if transcriber is not None else None,
        "wer": bool(wer and transcriber is not None),
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def config_digest(config: dict[str, Any]) -> str:
    """What makes two runs the same run: the settings, not the timestamp or the machine name."""
    relevant = {
        key: config[key]
        for key in ("manifest_sha256", "pipeline", "pipeline_version", "pipeline_settings", "asr", "wer")
        if key in config
    }
    payload = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_identity(config: dict[str, Any], *, stamp: str | None = None) -> str:
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sha = config.get("git_sha") or "nogit"
    return f"{stamp}-{sha}-{config_digest(config)[:8]}"


# -- clip selection ----------------------------------------------------------


def select_clips(
    manifest: dict[str, Any],
    *,
    clips: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """The clips this run scores, in manifest order. Unknown ids are an error, not a silence."""
    selected = list(manifest["clips"])
    if clips:
        wanted = [clip.strip() for clip in clips if clip.strip()]
        known = {clip["id"] for clip in selected}
        unknown = [clip for clip in wanted if clip not in known]
        if unknown:
            raise FetchError(f"no such clip(s) in the manifest: {', '.join(unknown)}")
        selected = [clip for clip in selected if clip["id"] in set(wanted)]
    if categories:
        wanted_categories = {category.strip() for category in categories if category.strip()}
        selected = [clip for clip in selected if clip["category"] in wanted_categories]
    if limit is not None:
        selected = selected[: max(0, limit)]
    return selected


# -- one clip ----------------------------------------------------------------


@dataclass(frozen=True)
class ClipMeasurement:
    """One clip's row, ready to be written into results.json."""

    payload: dict[str, Any]
    cache_key: str


def _wer_block(
    clip: dict[str, Any],
    source: np.ndarray,
    output: np.ndarray,
    sample_rate: int,
    transcriber: Transcriber,
) -> dict[str, Any]:
    """Input and output transcribed against the same reference: the delta is the clarity cost."""
    reference = clip.get("transcript")
    language = clip.get("language")
    if not isinstance(reference, str) or not reference.strip():
        return {"wer_error": "no reference transcript for this clip"}
    if language not in SPOKEN_LANGUAGES:
        return {"wer_error": f"language '{language}' is not scored by WER"}
    try:
        heard_input = transcriber.transcribe(source, sample_rate, language=language)
        heard_output = transcriber.transcribe(output, sample_rate, language=language)
    except AsrError as exc:
        return {"wer_error": str(exc)}
    except Exception as exc:  # a model failure on one clip must not lose a 90-minute run
        return {"wer_error": f"{type(exc).__name__}: {exc}"}
    block = wer_delta_points(reference, heard_input.text, heard_output.text)
    block["transcript_input"] = heard_input.text
    block["transcript_output"] = heard_output.text
    return block


def measure_clip(
    clip: dict[str, Any],
    *,
    data_dir: Path,
    pipeline: Pipeline,
    transcriber: Transcriber | None,
    wer: bool,
    config_key: str,
) -> ClipMeasurement:
    """Run one clip through the pipeline and measure everything the harness reports."""
    path = clip_path(clip, data_dir)
    sample_rate = int(clip["sample_rate"])
    source = load_clip(path, sample_rate)
    started = time.perf_counter()
    output = np.asarray(pipeline.run(source, sample_rate), dtype=np.float32)
    elapsed = time.perf_counter() - started
    if output.ndim != 1:
        raise ValueError(f"{clip['id']}: pipeline returned shape {output.shape}, expected mono 1-D")

    metrics = analyse(source, output, sample_rate)
    duration = len(source) / sample_rate if sample_rate else 0.0
    payload: dict[str, Any] = {
        "id": clip["id"],
        "category": clip["category"],
        "language": clip["language"],
        "path": clip["path"],
        "recipe": clip.get("recipe") or {},
        "duration_s": round(duration, 3),
        "sample_rate": sample_rate,
        "samples_in": metrics.samples_in,
        "samples_out": metrics.samples_out,
        "length_equal": metrics.length_equal,
        "level_change_db": metrics.level_change_db,
        "rtf": round(rtf(elapsed, duration), 4) if duration > 0 else None,
        "elapsed_s": round(elapsed, 3),
        "artifacts": {
            "clipping_ratio": metrics.artifacts.clipping_ratio,
            "clipped_samples": metrics.artifacts.clipped_samples,
            "peak": metrics.artifacts.peak,
            "dc_offset": metrics.artifacts.dc_offset,
            "dropouts": metrics.artifacts.dropouts,
            "longest_dropout_s": metrics.artifacts.longest_dropout_s,
            "discontinuities": metrics.artifacts.discontinuities,
        },
    }
    if wer and transcriber is not None:
        payload["wer"] = _wer_block(clip, source, output, sample_rate, transcriber)

    return ClipMeasurement(payload=payload, cache_key=clip_cache_key(config_key, clip, source, sample_rate))


def clip_cache_key(
    config_key: str, clip: dict[str, Any], source: np.ndarray, sample_rate: int
) -> str:
    """What makes a cached clip row reusable: the configuration, the clip, and the audio itself."""
    return hashlib.sha256(
        f"{config_key}:{clip['id']}:{audio_sha256(source, sample_rate)}".encode("ascii")
    ).hexdigest()


def cached_clip_row(
    cache_path: Path,
    *,
    config_key: str,
    clip: dict[str, Any],
    data_dir: Path,
) -> dict[str, Any] | None:
    """A previous result for this clip, without running the pipeline.

    `--resume` used to read the cache only *after* scoring the clip, so an interrupted run saved no
    work at all — it re-ran the separator and discarded the result. Decoding the clip just to hash
    its audio is the price of knowing whether it can be skipped, and it is ~1000x cheaper than the
    separation it replaces.
    """
    if not cache_path.is_file():
        return None
    sample_rate = int(clip["sample_rate"])
    source = load_clip(clip_path(clip, data_dir), sample_rate)
    return _read_cache(cache_path, clip_cache_key(config_key, clip, source, sample_rate))


# -- the suite ---------------------------------------------------------------


def _read_cache(path: Path, cache_key: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return cached.get("payload") if cached.get("key") == cache_key else None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomic: a killed run leaves the previous results.json intact, never half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates that never invent a value: an empty list averages to None, not 0."""
    scored = [row for row in rows if isinstance(row.get("wer"), dict) and "wer_delta_points" in row["wer"]]
    deltas = [float(row["wer"]["wer_delta_points"]) for row in scored]
    rtfs = [float(row["rtf"]) for row in rows if row.get("rtf") is not None]
    return {
        "clips": len(rows),
        "clips_scored_for_wer": len(scored),
        "wer_delta_mean_points": round(float(np.mean(deltas)), 2) if deltas else None,
        "wer_delta_worst_points": round(float(np.max(deltas)), 2) if deltas else None,
        "wer_delta_best_points": round(float(np.min(deltas)), 2) if deltas else None,
        "dropouts_total": int(sum(row["artifacts"]["dropouts"] for row in rows)),
        "discontinuities_total": int(sum(row["artifacts"]["discontinuities"] for row in rows)),
        "clipped_samples_total": int(sum(row["artifacts"]["clipped_samples"] for row in rows)),
        "length_mismatches": int(sum(1 for row in rows if not row["length_equal"])),
        "rtf_median": round(float(np.median(rtfs)), 4) if rtfs else None,
        "rtf_p95": round(float(np.percentile(rtfs, 95)), 4) if rtfs else None,
        "audio_minutes": round(sum(row["duration_s"] for row in rows) / 60.0, 2),
    }


def run_suite(
    manifest: dict[str, Any],
    *,
    manifest_path: Path,
    data_dir: Path,
    pipeline: Pipeline,
    out_dir: Path,
    transcriber: Transcriber | None = None,
    wer: bool = True,
    resume: bool = True,
    clips: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score the selected clips and write `results.json` incrementally. Returns the payload."""
    emit = progress or (lambda line: print(line, flush=True))
    selected = select_clips(manifest, clips=clips, categories=categories, limit=limit)
    if not selected:
        raise FetchError("no clips selected; check --clips/--category/--limit")

    config = build_config(
        manifest_path=manifest_path, pipeline=pipeline, transcriber=transcriber, wer=wer
    )
    key = config_digest(config)
    run_id = out_dir.name
    cache_dir = out_dir / CACHE_DIRNAME
    rows: list[dict[str, Any]] = []
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    scored_now = reused = 0

    for position, clip in enumerate(selected, start=1):
        cache_path = cache_dir / f"{clip['id']}.json"
        cached = (
            cached_clip_row(cache_path, config_key=key, clip=clip, data_dir=data_dir)
            if resume
            else None
        )
        if cached is not None:
            row = cached
            reused += 1
        else:
            measurement = measure_clip(
                clip,
                data_dir=data_dir,
                pipeline=pipeline,
                transcriber=transcriber,
                wer=bool(config["wer"]),
                config_key=key,
            )
            row = measurement.payload
            _write_json(cache_path, {"key": measurement.cache_key, "payload": row})
            scored_now += 1

        rows.append(row)
        wer_text = ""
        if isinstance(row.get("wer"), dict) and "wer_delta_points" in row["wer"]:
            wer_text = f" wer_delta {row['wer']['wer_delta_points']:+.2f}pt"
        rtf_text = f" rtf {row['rtf']:.3f}" if row.get("rtf") is not None else ""
        emit(f"[{position:>3}/{len(selected)}] {row['id']:<14} {row['duration_s']:>6.1f}s{rtf_text}{wer_text}")

        payload = {
            "run_id": run_id,
            "started_utc": started_utc,
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "peak_rss_mb": peak_rss_mb(),
            "config": config,
            "clips_requested": [clip["id"] for clip in selected],
            "clips": rows,
            "summary": summarise(rows),
        }
        _write_json(out_dir / CONFIG_NAME, payload)

    payload["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload["summary"] = summarise(rows)
    _write_json(out_dir / CONFIG_NAME, payload)
    emit(f"results: {out_dir / CONFIG_NAME}  ({scored_now} scored, {reused} from cache)")
    return payload


def write_results(payload: dict[str, Any], out_dir: Path) -> Path:
    """Rewrite a run's `results.json` (a caller that annotated the payload afterwards)."""
    return _write_json(out_dir / CONFIG_NAME, payload)


def peak_rss_mb() -> float | None:
    """Peak RSS of the process that ran the clips, in MB — a desktop figure, never a phone one.

    Recorded in the results so a report rendered later (or on another machine) still says what the
    run cost instead of reporting the renderer's own footprint.
    """
    try:
        import resource
    except ImportError:  # pragma: no cover - not available on Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes; both are positive, and this harness runs on Linux.
    return round(peak / 1024.0, 1)


def load_results(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FetchError(f"no results at {path}; run `python -m eval.harness` first")
    return json.loads(path.read_text(encoding="utf-8"))


# -- CLI ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.harness",
        description="Score a pipeline over the evaluation manifest and write results + a report.",
    )
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--data-dir", help="override the data directory holding the audio")
    parser.add_argument(
        "--pipeline",
        default="passthrough",
        choices=("passthrough", "gain", "mute", "product"),
        help="product = the T4 chain at --preset (needs the separator's weights)",
    )
    parser.add_argument(
        "--preset",
        default="balanced",
        choices=("gentle", "balanced", "strict"),
        help="sensitivity level for --pipeline product",
    )
    parser.add_argument(
        "--separator", default="htdemucs", help="registry model for --pipeline product"
    )
    parser.add_argument("--gain-db", type=float, default=-12.0, help="used by --pipeline gain")
    parser.add_argument("--mute-at", type=float, default=0.5, help="seconds into the clip (--pipeline mute)")
    parser.add_argument("--mute-ms", type=float, default=400.0, help="window length (--pipeline mute)")
    parser.add_argument("--clips", help="comma-separated clip ids (default: the whole manifest)")
    parser.add_argument("--category", help="comma-separated categories")
    parser.add_argument("--limit", type=int, help="score at most N clips (in manifest order)")
    parser.add_argument("--no-wer", action="store_true", help="skip transcription (fast, no WER)")
    parser.add_argument("--model", default=None, help="Whisper size for WER (default: small, D-025)")
    parser.add_argument("--compute-type", default=None, help="ctranslate2 compute type (default: int8)")
    parser.add_argument("--local-files-only", action="store_true", help="never download weights")
    parser.add_argument("--out", help="run directory (default: eval/results/<run-id>)")
    parser.add_argument("--no-resume", action="store_true", help="ignore cached per-clip results")
    parser.add_argument("--no-ab", action="store_true", help="skip the A/B export")
    parser.add_argument("--seed", type=int, default=7, help="blind-key seed for the A/B export")
    parser.add_argument("--report-only", action="store_true", help="re-render report.md from results.json")
    parser.add_argument("--quiet", action="store_true")
    return parser


def _pipeline_for(args: argparse.Namespace) -> Pipeline:
    if args.pipeline == "gain":
        return GainSeparator(gain_db=args.gain_db)
    if args.pipeline == "mute":
        return MuteSeparator(at_s=args.mute_at, duration_ms=args.mute_ms)
    if args.pipeline == "product":
        from .product_pipeline import build_product_pipeline

        return build_product_pipeline(args.preset, model=args.separator)
    return Passthrough()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from . import ab_export, results_report  # imported here so a --report-only run stays cheap

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out) if args.out else None
    try:
        if args.report_only:
            if out_dir is None:
                raise FetchError("--report-only needs --out <run directory>")
            payload = load_results(out_dir / CONFIG_NAME)
            results_report.write_report(payload, out_dir / "report.md")
            if not args.no_ab:
                ab_export.export_run(
                    payload,
                    pipeline=_pipeline_for(args),
                    out_dir=out_dir,
                    data_dir=resolve_data_dir(args.data_dir),
                    seed=args.seed,
                )
            if not args.quiet:
                print(f"report: {out_dir / 'report.md'}")
            return 0

        if not manifest_path.is_file():
            raise FetchError(f"no manifest at {manifest_path}; run `python -m eval.build_manifest`")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_dir = resolve_data_dir(args.data_dir)
        pipeline = _pipeline_for(args)

        transcriber = None
        if not args.no_wer:
            from .asr import DEFAULT_COMPUTE_TYPE, DEFAULT_MODEL

            transcriber = Transcriber(
                args.model or DEFAULT_MODEL,
                compute_type=args.compute_type or DEFAULT_COMPUTE_TYPE,
                local_files_only=args.local_files_only,
            )

        config = build_config(
            manifest_path=manifest_path,
            pipeline=pipeline,
            transcriber=transcriber,
            wer=not args.no_wer,
        )
        if out_dir is None:
            out_dir = RESULTS_ROOT / run_identity(config)
        out_dir.mkdir(parents=True, exist_ok=True)

        payload = run_suite(
            manifest,
            manifest_path=manifest_path,
            data_dir=data_dir,
            pipeline=pipeline,
            out_dir=out_dir,
            transcriber=transcriber,
            wer=not args.no_wer,
            resume=not args.no_resume,
            clips=args.clips.split(",") if args.clips else None,
            categories=args.category.split(",") if args.category else None,
            limit=args.limit,
            progress=None if args.quiet else (lambda line: print(line, flush=True)),
        )
        results_report.write_report(payload, out_dir / "report.md")
        if not args.no_ab:
            ab_export.export_run(
                payload, pipeline=pipeline, out_dir=out_dir, data_dir=data_dir, seed=args.seed
            )
        if not args.quiet:
            print(f"report: {out_dir / 'report.md'}")
    except (FetchError, AsrError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
