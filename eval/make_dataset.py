"""One command that rebuilds the whole evaluation set (T1 step 1.7).

    fetch → speech bank → music beds → mixes → manifest → report

Each stage is the module that owns it, called through its own CLI entry point, so this file is an
orchestrator and nothing else: there is no second copy of the fetch logic or of the mixing plan to
drift away from the one that is tested. A stage that fails stops the run immediately — a manifest
built from a half-generated set would look valid and measure nothing.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from . import build_manifest, fetch, mix, music, report, speech_bank
from .fetch import FetchError, resolve_data_dir

MANIFEST_PATH = Path("eval/manifest.json")
REPORT_PATH = Path("docs/reports/dataset.md")


def run(
    data_dir: Path,
    *,
    manifest_out: Path = MANIFEST_PATH,
    report_out: Path = REPORT_PATH,
    force: bool = False,
    skip_fetch: bool = False,
    make_report: bool = True,
    progress: bool = True,
) -> list[tuple[str, float]]:
    """Run every stage in order. Returns (stage, seconds); raises FetchError on the first failure."""
    data = str(data_dir)
    quiet = [] if progress else ["--quiet"]
    rebuild = ["--force"] if force else []

    stages: list[tuple[str, Callable[[], int]]] = []
    if not skip_fetch:
        stages.append(("fetch", lambda: fetch.main(["--data-dir", data, *quiet])))
    stages.append(
        ("speech_bank", lambda: speech_bank.main(["--data-dir", data, *rebuild, *quiet]))
    )
    stages.append(("music", lambda: music.main(["--make", "--data-dir", data, *rebuild, *quiet])))
    stages.append(("mix", lambda: mix.main(["--make", "--data-dir", data, *rebuild, *quiet])))
    stages.append(
        (
            "build_manifest",
            lambda: build_manifest.main(
                ["--data-dir", data, "--out", str(manifest_out), "--strict", *quiet]
            ),
        )
    )
    if make_report:
        stages.append(
            (
                "report",
                lambda: report.main(
                    [
                        "--data-dir",
                        data,
                        "--manifest",
                        str(manifest_out),
                        "--out",
                        str(report_out),
                        *quiet,
                    ]
                ),
            )
        )

    timings: list[tuple[str, float]] = []
    for name, action in stages:
        started = time.monotonic()
        code = action()
        elapsed = time.monotonic() - started
        timings.append((name, elapsed))
        if code != 0:
            raise FetchError(f"stage '{name}' failed (exit {code}); stopping here")
        if progress:
            print(f"[dataset] {name}: ok in {elapsed:.1f}s")
    return timings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.make_dataset",
        description="Rebuild the evaluation set from scratch: fetch, speech bank, beds, mixes, manifest.",
    )
    parser.add_argument("--data-dir", help="override the data directory (default eval/data)")
    parser.add_argument("--manifest-out", default=str(MANIFEST_PATH))
    parser.add_argument("--report-out", default=str(REPORT_PATH))
    parser.add_argument("--force", action="store_true", help="regenerate stages that already exist")
    parser.add_argument("--skip-fetch", action="store_true", help="use the corpora already on disk")
    parser.add_argument("--no-report", action="store_true", help="skip docs/reports/dataset.md")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir)
    try:
        timings = run(
            data_dir,
            manifest_out=Path(args.manifest_out),
            report_out=Path(args.report_out),
            force=args.force,
            skip_fetch=args.skip_fetch,
            make_report=not args.no_report,
            progress=not args.quiet,
        )
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    total = sum(seconds for _, seconds in timings)
    print(f"[dataset] {len(timings)} stage(s) in {total:.1f}s")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
