"""Resumable, checksum-verified fetch of the dataset's external sources (T1 step 1.2).

Two properties matter here:

* **Reproducible.** Every file has a pinned digest (`md5` and/or `sha256`) in
  `eval/sources.json`. A download whose digest does not match is deleted and reported, never
  used — a corrupted corpus would silently poison every later number.
* **Restartable.** Downloads go to `<target>.part` and continue from where they stopped using
  an HTTP `Range` request, because this machine's shell is capped at five minutes and the
  LibriSpeech archive is 338 MB. A server that ignores `Range` is detected and the file is
  restarted rather than appended to twice.

Nothing here runs at engine time; it is only used to rebuild `eval/data/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.error
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

REGISTRY_PATH = Path(__file__).with_name("sources.json")
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR_ENV = "VOICEISO_EVAL_DATA"
CHUNK = 1 << 20  # 1 MiB
PROGRESS_EVERY = 10 << 20  # print a line every 10 MiB
TIMEOUT_S = 60
USER_AGENT = "voiceiso-eval-fetch/0.1 (+https://github.com/siso-kh/Halalify)"

REQUIRED_KEYS = ("kind", "url", "target", "license", "attribution", "size_bytes")
KINDS = ("tar.gz", "parquet")


class FetchError(Exception):
    """A source could not be fetched, verified or unpacked."""


@dataclass(frozen=True)
class Source:
    name: str
    kind: str
    url: str
    target: str
    license: str
    attribution: str
    size_bytes: int
    md5: str | None = None
    sha256: str | None = None
    extract_to: str | None = None
    mirrors: tuple[str, ...] = ()
    homepage: str = ""

    @property
    def urls(self) -> tuple[str, ...]:
        return (self.url, *self.mirrors)


def load_sources(path: str | Path = REGISTRY_PATH) -> dict[str, Source]:
    """Read and validate the registry. A source without a licence is a hard error."""
    registry = Path(path)
    try:
        raw = json.loads(registry.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FetchError(f"source registry not found: {registry}") from None
    except json.JSONDecodeError as exc:
        raise FetchError(f"{registry.name}: invalid JSON: {exc.msg} (line {exc.lineno})") from None

    entries = raw.get("sources") if isinstance(raw, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise FetchError(f"{registry.name}: expected a non-empty 'sources' object")

    sources: dict[str, Source] = {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise FetchError(f"{registry.name}: source '{name}' must be an object")
        for key in REQUIRED_KEYS:
            if not entry.get(key):
                raise FetchError(f"{registry.name}: source '{name}' is missing '{key}'")
        if entry["kind"] not in KINDS:
            raise FetchError(
                f"{registry.name}: source '{name}' has kind {entry['kind']!r}; known: {', '.join(KINDS)}"
            )
        if not entry.get("md5") and not entry.get("sha256"):
            raise FetchError(
                f"{registry.name}: source '{name}' pins no checksum; an unverifiable download "
                "cannot be part of a reproducible dataset"
            )
        sources[name] = Source(
            name=name,
            kind=entry["kind"],
            url=entry["url"],
            target=entry["target"],
            license=entry["license"],
            attribution=entry["attribution"],
            size_bytes=int(entry["size_bytes"]),
            md5=entry.get("md5"),
            sha256=entry.get("sha256"),
            extract_to=entry.get("extract_to"),
            mirrors=tuple(entry.get("mirrors") or ()),
            homepage=entry.get("homepage") or "",
        )
    return sources


def resolve_data_dir(explicit: str | Path | None = None) -> Path:
    """`--data-dir` → `$VOICEISO_EVAL_DATA` → `eval/data` (gitignored)."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    env = os.environ.get(DATA_DIR_ENV)
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_DATA_DIR


def _digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_file(source: Source, path: Path) -> None:
    """Raise FetchError unless `path` matches the source's pinned size and digest."""
    if not path.exists():
        raise FetchError(f"{source.name}: missing {path}")
    size = path.stat().st_size
    if size != source.size_bytes:
        raise FetchError(f"{source.name}: {path.name} is {size} bytes, expected {source.size_bytes}")
    for algorithm, expected in (("md5", source.md5), ("sha256", source.sha256)):
        if not expected:
            continue
        actual = _digest(path, algorithm)
        if actual != expected:
            raise FetchError(
                f"{source.name}: {algorithm} mismatch for {path.name}\n"
                f"  expected {expected}\n  actual   {actual}"
            )


def _open(url: str, offset: int) -> tuple[object, int]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    return urllib.request.urlopen(request, timeout=TIMEOUT_S), offset


def download(source: Source, data_dir: Path, *, progress: bool = True) -> Path:
    """Fetch one source into `data_dir`, resuming a `.part` file. Returns the final path."""
    final = data_dir / source.target
    part = final.with_name(final.name + ".part")
    final.parent.mkdir(parents=True, exist_ok=True)

    if final.exists():
        verify_file(source, final)
        if progress:
            print(f"{source.name}: already present and verified ({final})")
        return final

    offset = part.stat().st_size if part.exists() else 0
    errors: list[str] = []
    for url in source.urls:
        try:
            response, offset = _open(url, offset)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():  # already complete: verify below
                break
            errors.append(f"{url}: HTTP {exc.code}")
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            errors.append(f"{url}: {exc}")
            continue

        with response:  # type: ignore[union-attr]
            status = getattr(response, "status", 200)
            if offset and status != 206:
                if progress:
                    print(f"{source.name}: server ignored Range; restarting the download")
                part.unlink(missing_ok=True)
                offset = 0
            write_mode = "ab" if offset else "wb"
            written = offset
            since_report = 0
            with part.open(write_mode) as handle:
                while True:
                    block = response.read(CHUNK)  # type: ignore[union-attr]
                    if not block:
                        break
                    handle.write(block)
                    written += len(block)
                    since_report += len(block)
                    if progress and since_report >= PROGRESS_EVERY:
                        since_report = 0
                        share = 100 * written / source.size_bytes if source.size_bytes else 0
                        print(f"{source.name}: {written / 1e6:.1f} MB ({share:.0f}%)")
            if written < source.size_bytes:
                errors.append(f"{url}: connection ended at {written} of {source.size_bytes} bytes")
                continue
            break
    else:
        raise FetchError(
            f"{source.name}: could not download from any URL\n  " + "\n  ".join(errors)
        )

    try:
        verify_file(source, part)
    except FetchError:
        part.unlink(missing_ok=True)
        raise
    part.replace(final)
    if progress:
        print(f"{source.name}: verified {final}")
    return final


def _safe_members(archive: tarfile.TarFile) -> Iterable[tarfile.TarInfo]:
    for member in archive.getmembers():
        name = member.name.replace("\\", "/")
        if name.startswith("/") or ".." in Path(name).parts:
            raise FetchError(f"archive member escapes the data directory: {member.name}")
        yield member


def extract(source: Source, data_dir: Path, *, progress: bool = True) -> Path | None:
    """Unpack a tar.gz source into `data_dir/<extract_to>`. Idempotent."""
    if not source.extract_to:
        return None
    destination = data_dir / source.extract_to
    archive_path = data_dir / source.target
    marker = destination / ".complete"
    if marker.exists():
        if progress:
            print(f"{source.name}: already unpacked in {destination}")
        return destination
    destination.mkdir(parents=True, exist_ok=True)
    if progress:
        print(f"{source.name}: unpacking into {destination}")
    with tarfile.open(archive_path, "r:gz") as archive:
        archive.extractall(  # noqa: S202 — members are checked, and filter="data" drops links
            destination, members=_safe_members(archive), filter="data"
        )
    marker.write_text(source.md5 or source.sha256 or "", encoding="utf-8")
    return destination


def fetch(
    sources: dict[str, Source],
    data_dir: Path,
    *,
    names: Sequence[str] | None = None,
    progress: bool = True,
) -> list[Path]:
    """Download (and unpack) the requested sources, verifying each one."""
    selected = list(sources) if not names else list(names)
    unknown = [name for name in selected if name not in sources]
    if unknown:
        raise FetchError(f"unknown source(s): {', '.join(unknown)}; known: {', '.join(sources)}")
    paths: list[Path] = []
    for name in selected:
        source = sources[name]
        path = download(source, data_dir, progress=progress)
        paths.append(path)
        extract(source, data_dir, progress=progress)
    return paths


def describe(sources: dict[str, Source], data_dir: Path) -> str:
    """What `--dry-run` prints: where each file goes, how big it is, what licence it carries."""
    total = sum(source.size_bytes for source in sources.values())
    lines = [f"data directory: {data_dir}", f"sources: {len(sources)} ({total / 1e6:.0f} MB total)"]
    for source in sources.values():
        lines.append(f"  {source.name}  [{source.license}]  {source.size_bytes / 1e6:.1f} MB")
        lines.append(f"    url:    {source.url}")
        lines.append(f"    target: {source.target}")
        if source.extract_to:
            lines.append(f"    unpack: {source.extract_to}")
        digest = ", ".join(
            part for part in (f"md5 {source.md5}" if source.md5 else "", f"sha256 {source.sha256}" if source.sha256 else "") if part
        )
        lines.append(f"    pinned: {digest}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.fetch",
        description="Download and verify the evaluation dataset's external sources.",
    )
    parser.add_argument("--only", action="append", metavar="NAME", help="fetch one source (repeatable)")
    parser.add_argument("--data-dir", help=f"override the data directory (default $<{DATA_DIR_ENV}> or eval/data)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and download nothing")
    parser.add_argument("--verify", action="store_true", help="only re-check files already on disk")
    parser.add_argument("--quiet", action="store_true", help="no per-file progress")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir)
    try:
        sources = load_sources()
        if args.only:
            unknown = [name for name in args.only if name not in sources]
            if unknown:
                raise FetchError(f"unknown source(s): {', '.join(unknown)}; known: {', '.join(sources)}")
            sources = {name: sources[name] for name in args.only}

        if args.dry_run:
            print(describe(sources, data_dir))
            return 0

        if args.verify:
            for name, source in sources.items():
                path = data_dir / source.target
                verify_file(source, path)
                print(f"{name}: ok ({path})")
            return 0

        fetch(sources, data_dir, progress=not args.quiet)
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
