"""The `eval/local/` intake: clips you recorded yourself (D-022).

Every other clip in the evaluation set is either fetched (two pinned corpora) or generated
(speech bank, music beds, mixes), so it can be rebuilt by script and is never committed. Your
own recordings are the exception: they cannot be reproduced, so the audio is committed and the
manifest is built from `eval/local/index.json`.

This module is the whole contract between you and the evaluation set. Each entry names a file,
the licence you grant it, and what it contains; the code then checks the file really is what
the entry claims — exists, right container, right size, readable, 10–60 s, a sample rate the
schema accepts — before producing a manifest clip. A clip is never added on trust alone: a bad
entry is reported and excluded, so a broken upload cannot silently skew a benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voiceiso.audio.probe import probe

from .schema import (
    CATEGORIES,
    CHANNELS,
    Issue,
    LANGUAGES,
    LOCAL_ROOT,
    MAX_DURATION_S,
    MIN_DURATION_S,
    NO_LANGUAGE,
    SAMPLE_RATES,
    SCHEMA_VERSION,
    USER_CATEGORY,
    USER_SOURCE,
    validate_manifest,
)

INDEX_NAME = "index.json"
INDEX_VERSION = 1
#: Per-file and total limits: comfortable for a handful of real clips, well under GitHub's
#: 50 MB warning threshold, and inside the workspace's checkpoint budget.
MAX_CLIP_BYTES = 20 * 1024 * 1024
MAX_TOTAL_BYTES = 60 * 1024 * 1024
AUDIO_SUFFIXES = (".wav", ".flac")

#: Fields an index entry may carry, with the ones that must be present.
REQUIRED_ENTRY_FIELDS = ("file", "license")
OPTIONAL_ENTRY_FIELDS = (
    "category",
    "language",
    "speakers",
    "transcript",
    "music_type",
    "content",
    "notes",
)


@dataclass(frozen=True)
class LocalClip:
    """One accepted clip, ready to be merged into the manifest."""

    entry: dict[str, Any]
    path: Path
    size_bytes: int
    sha256: str


@dataclass
class LocalResult:
    clips: list[LocalClip] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def total_bytes(self) -> int:
        return sum(clip.size_bytes for clip in self.clips)

    @property
    def manifest(self) -> dict[str, Any]:
        """The fragment `build_manifest.py` merges: same shape as `eval/manifest.json`."""
        return {"version": SCHEMA_VERSION, "clips": [dict(clip.entry) for clip in self.clips]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _human_bytes(count: int) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if count < 1024 or unit == "GB":
            return f"{count:.0f} {unit}" if unit == "B" else f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} GB"  # pragma: no cover


class _EntryChecker:
    """Validates one index entry and turns it into a manifest clip."""

    def __init__(self, raw: Any, index: int, root: Path) -> None:
        self.raw = raw
        self.where = f"clips[{index}]"
        self.root = root
        self.issues: list[Issue] = []
        self.entry: dict[str, Any] | None = None
        self.path: Path | None = None
        self.size_bytes = 0
        self.sha256 = ""

    def error(self, field_name: str, message: str) -> None:
        self.issues.append(Issue("error", self.where, field_name, message))

    def _check_file(self) -> Path | None:
        if not isinstance(self.raw, dict):
            self.error("", f"expected an object, got {type(self.raw).__name__}")
            return None
        for name in REQUIRED_ENTRY_FIELDS:
            if not self.raw.get(name):
                self.error(name, "is required")
        raw_file = self.raw.get("file")
        if not isinstance(raw_file, str) or not raw_file.strip():
            self.error("file", "must name a file inside eval/local/")
            return None
        relative = raw_file.replace("\\", "/").strip()
        self.where = f"clips[{self.where.split('[')[1].rstrip(']')}] ({relative})"
        parts = relative.split("/")
        if relative.startswith("/") or ".." in parts:
            self.error("file", "must be a relative path with no '..'")
            return None
        if not relative.lower().endswith(AUDIO_SUFFIXES):
            allowed = ", ".join(AUDIO_SUFFIXES)
            self.error("file", f"'{relative}' must be one of {allowed} (convert it first)")
            return None
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root.resolve()):
            self.error("file", "must stay inside eval/local/")
            return None
        if not path.is_file():
            self.error("file", f"'{relative}' does not exist in eval/local/")
            return None
        self.path = path
        return path

    def _check_size(self, path: Path) -> bool:
        size = path.stat().st_size
        self.size_bytes = size
        if size > MAX_CLIP_BYTES:
            self.error(
                "file",
                f"{_human_bytes(size)} is over the {_human_bytes(MAX_CLIP_BYTES)} per-clip limit; "
                f"trim it or supply a shorter excerpt",
            )
            return False
        if size == 0:
            self.error("file", "the file is empty")
            return False
        return True

    def _probe(self, path: Path) -> dict[str, Any] | None:
        try:
            info = probe(path)
        except Exception as exc:  # a corrupt or unreadable file is a user error, not a crash
            self.error("file", f"cannot decode '{path.name}': {exc}")
            return None
        if not MIN_DURATION_S <= info.duration_s <= MAX_DURATION_S:
            self.error(
                "duration_s",
                f"{info.duration_s:.1f} s is outside {MIN_DURATION_S:g}-{MAX_DURATION_S:g} s; "
                f"trim or pad the clip",
            )
            return None
        if info.sample_rate not in SAMPLE_RATES:
            allowed = ", ".join(str(rate) for rate in SAMPLE_RATES)
            self.error(
                "sample_rate",
                f"{info.sample_rate} Hz is not one of {allowed}; convert with "
                f"`ffmpeg -i in -ac 1 -ar 48000 out.wav`",
            )
            return None
        if info.channels not in CHANNELS:
            self.error("channels", f"{info.channels} channels; supply mono or stereo")
            return None
        return {
            "duration_s": round(info.duration_s, 3),
            "sample_rate": info.sample_rate,
            "channels": info.channels,
        }

    def _build(self, relative: str, info: dict[str, Any], number: int) -> dict[str, Any]:
        raw = self.raw
        category = raw.get("category") or USER_CATEGORY
        language = raw.get("language") or NO_LANGUAGE
        prefix = CATEGORIES[category].prefix if category in CATEGORIES else "usr"
        token = "nn" if language == NO_LANGUAGE else language
        entry: dict[str, Any] = {
            "id": f"{prefix}-{token}-{number:02d}",
            "path": f"{LOCAL_ROOT}/{relative}",
            "category": category,
            "language": language,
            "duration_s": info["duration_s"],
            "sample_rate": info["sample_rate"],
            "channels": info["channels"],
            "source_url": USER_SOURCE,
            "source_ids": [f"local:{relative}"],
            "license": raw.get("license"),
            "checksum_sha256": _sha256(self.path) if self.path else "",
            "speakers": raw.get("speakers", 1),
            "recipe": {"generator": "user-provided"},
        }
        for name in ("transcript", "music_type"):
            if raw.get(name):
                entry[name] = raw[name]
        if raw.get("content"):
            entry["recipe"]["content"] = raw["content"]
        notes = raw.get("notes")
        entry["notes"] = (
            f"{notes} (user-provided: {relative})" if notes else f"user-provided: {relative}"
        )
        return entry

    def run(self, number: int) -> LocalClip | None:
        path = self._check_file()
        if path is None or self.issues:
            return None
        if not self._check_size(path):
            return None
        info = self._probe(path)
        if info is None:
            return None
        relative = str(self.raw["file"]).replace("\\", "/").strip()
        entry = self._build(relative, info, number)
        # The schema is the single source of truth: category/language/transcript/speaker
        # rules are not re-implemented here, they are delegated.
        schema_result = validate_manifest({"version": SCHEMA_VERSION, "clips": [entry]})
        if schema_result.errors:
            for issue in schema_result.errors:
                self.issues.append(Issue("error", self.where, issue.field, issue.message))
            return None
        return LocalClip(entry=entry, path=path, size_bytes=self.size_bytes, sha256=entry["checksum_sha256"])


def load_local(
    index_path: str | Path | None = None,
    *,
    root: str | Path | None = None,
) -> LocalResult:
    """Read `eval/local/index.json`, check every file it names, and build manifest clips."""
    # The index always lives inside the clip folder, so an explicit --index implies its root;
    # that keeps `python -m eval.local --index /elsewhere/index.json` self-consistent.
    if root is not None:
        root_path = Path(root)
    elif index_path is not None:
        root_path = Path(index_path).parent
    else:
        root_path = Path(LOCAL_ROOT)
    index_file = Path(index_path) if index_path is not None else root_path / INDEX_NAME
    result = LocalResult()

    if not index_file.is_file():
        result.issues.append(Issue("error", str(index_file), "", "no index.json: nothing to ingest"))
        return result
    try:
        data = json.loads(index_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        result.issues.append(
            Issue("error", str(index_file), "", f"invalid JSON: {exc.msg} (line {exc.lineno})")
        )
        return result

    if not isinstance(data, dict):
        result.issues.append(Issue("error", str(index_file), "", "top level must be a JSON object"))
        return result
    if data.get("version") != INDEX_VERSION:
        result.issues.append(
            Issue(
                "error",
                str(index_file),
                "version",
                f"expected index version {INDEX_VERSION}, got {data.get('version')!r}",
            )
        )
        return result
    raw_clips = data.get("clips")
    if not isinstance(raw_clips, list):
        result.issues.append(Issue("error", str(index_file), "clips", "must be a list"))
        return result

    seen_files: dict[str, int] = {}
    counters: dict[tuple[str, str], int] = {}
    for index, raw in enumerate(raw_clips):
        name = raw.get("file") if isinstance(raw, dict) else None
        if isinstance(name, str) and name:
            key = name.replace("\\", "/").strip()
            if key in seen_files:
                result.issues.append(
                    Issue(
                        "error",
                        f"clips[{index}] ({key})",
                        "file",
                        f"duplicate of clips[{seen_files[key]}]",
                    )
                )
                continue
            seen_files[key] = index
        category = (raw.get("category") if isinstance(raw, dict) else None) or USER_CATEGORY
        language = (raw.get("language") if isinstance(raw, dict) else None) or NO_LANGUAGE
        token = "nn" if language == NO_LANGUAGE else str(language)
        prefix = CATEGORIES[category].prefix if category in CATEGORIES else "usr"
        counters[(prefix, token)] = counters.get((prefix, token), 0) + 1
        checker = _EntryChecker(raw, index, root_path)
        clip = checker.run(counters[(prefix, token)])
        result.issues.extend(checker.issues)
        if clip is not None:
            result.clips.append(clip)

    if result.total_bytes > MAX_TOTAL_BYTES:
        result.issues.append(
            Issue(
                "error",
                str(index_file),
                "clips",
                f"{_human_bytes(result.total_bytes)} of clips exceeds the "
                f"{_human_bytes(MAX_TOTAL_BYTES)} total limit",
            )
        )
    return result


def format_table(result: LocalResult) -> str:
    """One line per accepted clip, the way `--check` prints it."""
    if not result.clips:
        return "no user-provided clips (eval/local/index.json lists none)"
    rows = [("file", "category", "lang", "dur", "sr", "ch", "size")]
    for clip in result.clips:
        entry = clip.entry
        rows.append(
            (
                Path(entry["path"]).name,
                entry["category"],
                entry["language"],
                f"{entry['duration_s']:.1f}s",
                str(entry["sample_rate"]),
                str(entry["channels"]),
                _human_bytes(clip.size_bytes),
            )
        )
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    lines = [
        "  ".join(cell.ljust(widths[column]) for column, cell in enumerate(row)).rstrip()
        for row in rows
    ]
    lines.append(
        f"\n{len(result.clips)} clip(s), {_human_bytes(result.total_bytes)} of "
        f"{_human_bytes(MAX_TOTAL_BYTES)}"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.local",
        description="Check the user-provided clips in eval/local/ and emit their manifest fragment.",
    )
    parser.add_argument(
        "--index", default=str(Path(LOCAL_ROOT) / INDEX_NAME), help="index file to read"
    )
    parser.add_argument(
        "--emit", metavar="PATH", help="write the manifest fragment (merged by build_manifest)"
    )
    parser.add_argument(
        "--check", action="store_true", help="validate only; this is the default action"
    )
    parser.add_argument("--quiet", action="store_true", help="print nothing on success")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = load_local(args.index)

    for issue in result.errors:
        print(issue, file=sys.stderr)

    if args.emit and result.ok:
        target = Path(args.emit)
        target.write_text(json.dumps(result.manifest, indent=2) + "\n", encoding="utf-8")
        if not args.quiet:
            print(f"wrote {len(result.clips)} clip(s) to {target}")

    if not args.quiet and not args.emit:
        print(format_table(result))

    if not result.ok:
        print(f"\n{len(result.errors)} error(s) in {args.index}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
