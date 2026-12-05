"""`voiceiso` command line.

T0 ships `probe` only. `run` and `compare` arrive with T4; no placeholder command is
registered before it works.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import __version__
from .audio.probe import describe, probe
from .errors import VoiceIsoError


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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            return _cmd_probe(args)
    except VoiceIsoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return 130
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
