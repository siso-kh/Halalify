"""`python -m eval.validate_manifest <manifest.json> [--stats]`

Exit code 0 when the manifest is valid, 1 when it is not (the failing field is named on
stderr). `--stats` prints the coverage matrix; it is printed for an invalid manifest too, so
a half-built dataset shows what is still missing.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from .schema import format_matrix, load_manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.validate_manifest",
        description="Validate the evaluation manifest and show its coverage matrix.",
    )
    parser.add_argument("manifest", nargs="?", default="eval/manifest.json", help="manifest file")
    parser.add_argument("--stats", action="store_true", help="print the coverage matrix")
    parser.add_argument("--quiet", action="store_true", help="print nothing on success")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat coverage gaps (below target, missing language) as errors",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = load_manifest(args.manifest, strict=args.strict)

    for warning in result.warnings:
        print(warning, file=sys.stderr)
    for error in result.errors:
        print(error, file=sys.stderr)

    if args.stats and result.clips:
        print(format_matrix(result.stats))

    if not result.ok:
        print(
            f"\n{len(result.errors)} error(s) in {args.manifest}",
            file=sys.stderr,
        )
        return 1

    if not args.quiet and not args.stats:
        print(f"ok: {len(result.clips)} clips in {args.manifest}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
