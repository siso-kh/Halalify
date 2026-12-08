"""`voiceiso` command line.

T0 shipped `probe`; T4 adds `run`. `compare` arrives with the rest of 4.9.

`main` takes optional `separator` and `cancel` arguments so a test can drive the whole CLI —
exit codes, progress lines, cleanup — with a deterministic separator instead of downloading
weights. Nothing user-facing reaches for them.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import __version__
from .audio.probe import describe, probe
from .cancel import CancelToken, sigint_cancels
from .compare import DEFAULT_SEGMENT_S
from .errors import UnsupportedInput, VoiceIsoError
from .models.base import DEFAULT_CHUNK_MS, Separator
from .presets import DEFAULT_PRESET


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voiceiso",
        description="Isolate voice from music and background instrumentation.",
    )
    parser.add_argument("--version", action="version", version=f"voiceiso {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="inspect an input file and check it is supported")
    p_probe.add_argument("input", help="audio or video file to inspect")
    p_probe.add_argument("--json", action="store_true", help="machine-readable output")

    p_run = sub.add_parser("run", help="clean the voice in an audio or video file")
    p_run.add_argument("input", help="audio or video file to clean")
    p_run.add_argument(
        "-o",
        "--output",
        required=True,
        help="destination: .wav or .mp3, or .mp4/.m4v/.mov/.webm to keep the picture",
    )
    p_run.add_argument(
        "-s",
        "--sensitivity",
        default=DEFAULT_PRESET,
        help=f"how hard to separate: gentle, balanced or strict (default: {DEFAULT_PRESET})",
    )
    p_run.add_argument("--model", default="htdemucs", help="separator to run (default: htdemucs)")
    p_run.add_argument(
        "--chunk-ms",
        type=float,
        default=DEFAULT_CHUNK_MS,
        help=(
            "audio per model call in ms (default: {default:g}). A neural model whose receptive "
            "field is longer than this pads every call to its segment: run htdemucs with "
            "--chunk-ms 7800 for its native 7.8 s window (D-027)"
        ).format(default=DEFAULT_CHUNK_MS),
    )
    p_run.add_argument(
        "--progress",
        choices=("human", "json"),
        default="human",
        help="progress format on stderr: one line, or one JSON object per chunk",
    )
    p_run.add_argument(
        "--overwrite", action="store_true", help="replace the destination if it already exists"
    )
    p_run.add_argument(
        "--json", action="store_true", help="print a machine-readable summary on stdout"
    )

    p_compare = sub.add_parser(
        "compare", help="compare an original and a cleaned file, and write an A/B file to listen to"
    )
    p_compare.add_argument("original", help="the file before cleaning")
    p_compare.add_argument("cleaned", help="the file after cleaning")
    p_compare.add_argument(
        "-o", "--output", help="write an alternating A/B file (.wav or .mp3) to listen to"
    )
    p_compare.add_argument(
        "--segment",
        type=float,
        default=DEFAULT_SEGMENT_S,
        help=f"seconds per side in the A/B file (default: {DEFAULT_SEGMENT_S:g})",
    )
    p_compare.add_argument(
        "--json", action="store_true", help="print a machine-readable summary on stdout"
    )
    return parser


def _cmd_probe(args: argparse.Namespace) -> int:
    info = probe(args.input)
    if args.json:
        payload = {
            "path": str(info.path),
            "container": info.container,
            "codec": info.codec,
            "sample_rate": info.sample_rate,
            "channels": info.channels,
            "duration_s": info.duration_s,
            "sample_count": info.sample_count,
            "size_bytes": info.size_bytes,
            "has_video": info.has_video,
            "video_codec": info.video_codec,
            "bit_rate": info.bit_rate,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(describe(info))
    return 0


def _cmd_run(
    args: argparse.Namespace,
    separator: Separator | None = None,
    cancel: CancelToken | None = None,
) -> int:
    from .progress import ProgressReporter
    from .run import run_file

    engine = separator
    if engine is None:
        from .errors import MissingTool
        from .models import registry

        try:
            engine = registry.load(args.model)
        except registry.UnknownModel as exc:
            raise UnsupportedInput(str(exc)) from None
        except registry.ModelUnavailable as exc:
            raise MissingTool(str(exc)) from None

    token = cancel if cancel is not None else CancelToken()
    reporter = ProgressReporter(mode=args.progress)
    with sigint_cancels(token):
        result = run_file(
            args.input,
            args.output,
            separator=engine,
            preset=args.sensitivity,
            progress=reporter,
            cancel=token,
            overwrite=args.overwrite,
            chunk_ms=args.chunk_ms,
        )
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(
            f"wrote {result.destination} ({result.duration_s:.2f} s, {result.sample_count} "
            f"samples, {result.preset} preset v{result.preset_version}, {result.model})"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from .compare import compare, describe

    result = compare(args.original, args.cleaned, output=args.output, segment_s=args.segment)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print(describe(result))
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    separator: Separator | None = None,
    cancel: CancelToken | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            return _cmd_probe(args)
        if args.command == "run":
            return _cmd_run(args, separator=separator, cancel=cancel)
        if args.command == "compare":
            return _cmd_compare(args)
    except VoiceIsoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
