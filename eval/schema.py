"""Manifest schema for the evaluation dataset (T1).

The manifest is the single contract between the clip set and everything downstream: the
harness reads it, the report is generated from it, and the coverage matrix is checked
against it. It is therefore validated strictly — a clip with no licence or an impossible
duration is an error, not a warning, because a number produced from such a clip cannot be
reported honestly (work statement §9.4, D-003).

Rules live here; the CLI in `eval/validate_manifest.py` only formats the result.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MIN_DURATION_S = 10.0
MAX_DURATION_S = 60.0
SAMPLE_RATES = (16_000, 44_100, 48_000)
CHANNELS = (1, 2)
SPOKEN_LANGUAGES = ("en", "ar")
NO_LANGUAGE = "none"
LANGUAGES = (*SPOKEN_LANGUAGES, NO_LANGUAGE)
DATA_ROOT = "eval/data"
#: User-provided clips are committed (D-022), so they live outside the gitignored data root.
LOCAL_ROOT = "eval/local"
#: The only non-URL `source_url` accepted: a clip the user recorded themselves.
USER_SOURCE = "user-provided"
USER_CATEGORY = "user-recorded"
SNR_RANGE = (-30.0, 30.0)


@dataclass(frozen=True)
class Category:
    """One row of the coverage matrix."""

    name: str
    prefix: str
    #: None means "not asserted": a user clip may or may not carry speech/music, so the
    #: matching schema fields stay optional instead of being guessed.
    has_speech: bool | None
    has_music: bool | None
    #: None means "no fixed target": the category is reported but not part of the matrix.
    target: int | None


CATEGORY_LIST = (
    Category("lecture-music", "lec", has_speech=True, has_music=True, target=8),
    Category("news-bed", "news", has_speech=True, has_music=True, target=8),
    Category("spoken-instruments", "inst", has_speech=True, has_music=True, target=6),
    Category("conversation", "conv", has_speech=True, has_music=True, target=6),
    Category("phone-noisy", "phone", has_speech=True, has_music=False, target=6),
    Category("music-only", "mus", has_speech=False, has_music=True, target=8),
    Category("speech-only", "spch", has_speech=True, has_music=False, target=6),
    Category("silence", "sil", has_speech=False, has_music=False, target=2),
    # User-recorded material (D-022). Variable size by design: it adds real-world realism
    # without silently changing the 50-clip matrix targets.
    Category(USER_CATEGORY, "usr", has_speech=None, has_music=None, target=None),
)
CATEGORIES = {category.name: category for category in CATEGORY_LIST}

#: Speech over music: the category that carries both a transcript and an SNR.
MIXED_CATEGORIES = tuple(
    category.name
    for category in CATEGORY_LIST
    if category.has_speech is True and category.has_music is True
)
SPEECH_CATEGORIES = tuple(category.name for category in CATEGORY_LIST if category.has_speech is True)
SILENT_CATEGORIES = tuple(category.name for category in CATEGORY_LIST if category.has_speech is False)
VARIABLE_CATEGORIES = tuple(
    category.name for category in CATEGORY_LIST if category.has_speech is None
)

#: Ids are `<category prefix>-<lang>-<nn>`; clips without speech use `nn` for the language.
ID_PATTERN = re.compile(
    r"^(?P<prefix>" + "|".join(category.prefix for category in CATEGORY_LIST) + r")"
    r"-([a-z]{2})-(\d{2})$"
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_FIELDS = (
    "id",
    "path",
    "category",
    "language",
    "duration_s",
    "sample_rate",
    "channels",
    "source_url",
    "license",
    "checksum_sha256",
    "speakers",
)


@dataclass(frozen=True)
class Issue:
    """One validation problem, located precisely enough to fix without guessing."""

    level: str  # "error" | "warning"
    where: str  # "clips[3] (lec-en-04)" or "manifest"
    field: str
    message: str

    def __str__(self) -> str:
        target = f"{self.where}.{self.field}" if self.field else self.where
        return f"{self.level}: {target}: {self.message}"


@dataclass(frozen=True)
class Clip:
    """A validated manifest entry."""

    id: str
    path: str
    category: str
    language: str
    duration_s: float
    sample_rate: int
    channels: int
    source_url: str
    license: str
    checksum_sha256: str
    speakers: int
    transcript: str | None = None
    music_type: str | None = None
    snr_db: float | None = None
    source_ids: tuple[str, ...] = ()
    recipe: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @property
    def is_mixed(self) -> bool:
        return self.category in MIXED_CATEGORIES

    @property
    def has_speech(self) -> bool:
        return self.category in SPEECH_CATEGORIES


@dataclass
class Stats:
    """What the coverage matrix needs to know, computed from the validated clips."""

    counts: dict[str, int]
    languages: dict[str, int]
    total_duration_s: float
    shortest_s: float
    longest_s: float

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def gaps(self) -> dict[str, tuple[int, int]]:
        """Categories below or above their target: name -> (count, target)."""
        return {
            category.name: (self.counts.get(category.name, 0), category.target)
            for category in CATEGORY_LIST
            if category.target is not None and self.counts.get(category.name, 0) != category.target
        }


@dataclass
class ValidationResult:
    clips: list[Clip]
    issues: list[Issue]
    stats: Stats

    @property
    def errors(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors


def is_user_clip(raw: dict[str, Any]) -> bool:
    """True for a clip the user recorded themselves (D-022).

    One marker decides both the provenance and the path rule, so a generated clip cannot claim
    `user-provided` and a committed clip cannot hide in the gitignored data root.
    """
    recipe = raw.get("recipe")
    return isinstance(recipe, dict) and recipe.get("generator") == USER_SOURCE


def _is_number(value: Any) -> bool:
    """True for real numbers only: `bool` is an `int` in Python and must not sneak through."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _format_number(value: float) -> str:
    return f"{value:g}"


class _Checker:
    """Collects issues for one clip; keeps the rule list in one readable place."""

    def __init__(self, raw: Any, index: int) -> None:
        self.raw = raw
        self.where = f"clips[{index}]"
        self.issues: list[Issue] = []

    def error(self, field_name: str, message: str) -> None:
        self.issues.append(Issue("error", self.where, field_name, message))

    def warn(self, field_name: str, message: str) -> None:
        self.issues.append(Issue("warning", self.where, field_name, message))

    # -- individual rules -------------------------------------------------

    def require_fields(self) -> None:
        if not isinstance(self.raw, dict):
            self.error("", f"expected an object, got {type(self.raw).__name__}")
            return
        for name in REQUIRED_FIELDS:
            if name not in self.raw or self.raw[name] is None:
                self.error(name, "is required")

    def check_id(self) -> None:
        raw_id = self.raw.get("id")
        if not isinstance(raw_id, str):
            self.error("id", "must be a string")
            return
        self.where = f"clips[{self.where.split('[')[1].rstrip(']')}] ({raw_id})"
        match = ID_PATTERN.match(raw_id)
        if not match:
            prefixes = ", ".join(category.prefix for category in CATEGORY_LIST)
            self.error(
                "id",
                f"'{raw_id}' must look like <prefix>-<lang>-<nn>, prefix one of: {prefixes}",
            )
            return
        category = self.raw.get("category")
        if isinstance(category, str) and category in CATEGORIES:
            expected = CATEGORIES[category].prefix
            if match.group("prefix") != expected:
                self.error(
                    "id",
                    f"prefix '{match.group('prefix')}' does not match category "
                    f"'{category}' (expected '{expected}')",
                )
        language = self.raw.get("language")
        if isinstance(language, str) and language in LANGUAGES:
            # Clips without speech carry no language, so their id uses the neutral token "nn".
            token = "nn" if language == NO_LANGUAGE else language
            if match.group(2) != token:
                self.error(
                    "id",
                    f"language part '{match.group(2)}' does not match language '{language}' "
                    f"(expected '{token}')",
                )

    def check_category_and_language(self) -> None:
        category = self.raw.get("category")
        language = self.raw.get("language")
        if not isinstance(category, str) or category not in CATEGORIES:
            self.error("category", f"unknown category {category!r}; known: {', '.join(CATEGORIES)}")
            return
        if not isinstance(language, str) or language not in LANGUAGES:
            self.error("language", f"must be one of {', '.join(LANGUAGES)}")
            return
        if category in SPEECH_CATEGORIES and language == NO_LANGUAGE:
            self.error("language", f"category '{category}' carries speech, so language cannot be 'none'")
        if category in SILENT_CATEGORIES and language != NO_LANGUAGE:
            self.error("language", f"category '{category}' has no speech, so language must be 'none'")

    def check_duration(self) -> None:
        duration = self.raw.get("duration_s")
        if not _is_number(duration):
            self.error("duration_s", "must be a number")
            return
        if not math.isfinite(float(duration)) or duration <= 0:
            self.error("duration_s", "must be a finite positive number")
            return
        if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
            self.error(
                "duration_s",
                f"{_format_number(duration)} s is outside {MIN_DURATION_S:g}-{MAX_DURATION_S:g} s",
            )

    def check_format(self) -> None:
        sample_rate = self.raw.get("sample_rate")
        if not _is_number(sample_rate) or int(sample_rate) != sample_rate:
            self.error("sample_rate", "must be an integer")
        elif int(sample_rate) not in SAMPLE_RATES:
            self.error(
                "sample_rate",
                f"{int(sample_rate)} Hz is not one of {', '.join(str(r) for r in SAMPLE_RATES)}",
            )
        channels = self.raw.get("channels")
        if not _is_number(channels) or int(channels) != channels:
            self.error("channels", "must be an integer")
        elif int(channels) not in CHANNELS:
            self.error("channels", f"must be 1 or 2, got {int(channels)}")

    def check_provenance(self) -> None:
        license_name = self.raw.get("license")
        if not isinstance(license_name, str) or not license_name.strip():
            self.error("license", "must name the licence (an empty licence is unusable, D-003)")
        source_url = self.raw.get("source_url")
        if source_url == USER_SOURCE and is_user_clip(self.raw):
            pass  # Own recording: no upstream URL exists, and inventing one would be a lie.
        elif not isinstance(source_url, str) or not source_url.startswith(("https://", "http://")):
            self.error(
                "source_url",
                f"must be an http(s) URL, or '{USER_SOURCE}' on a '{USER_CATEGORY}' clip",
            )
        checksum = self.raw.get("checksum_sha256")
        if not isinstance(checksum, str) or not SHA256_PATTERN.match(checksum):
            self.error("checksum_sha256", "must be 64 lowercase hex characters")
        source_ids = self.raw.get("source_ids")
        if source_ids is not None and not (
            isinstance(source_ids, list) and all(isinstance(item, str) for item in source_ids)
        ):
            self.error("source_ids", "must be a list of strings when present")

    def check_path(self) -> None:
        raw_path = self.raw.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            self.error("path", "must be a string")
            return
        parts = raw_path.replace("\\", "/").split("/")
        if ".." in parts or raw_path.startswith("/"):
            self.error("path", "must be relative and stay inside the data directory")
            return
        # Two homes: generated audio under the gitignored data root, or a clip the user
        # recorded, which is committed under eval/local/ (D-022). Nothing else is allowed.
        if is_user_clip(self.raw):
            if not raw_path.startswith(LOCAL_ROOT + "/"):
                self.error("path", f"a user-provided clip must live under '{LOCAL_ROOT}/'")
        elif not raw_path.startswith(DATA_ROOT + "/"):
            self.error(
                "path",
                f"must live under '{DATA_ROOT}/' (generated audio is never committed, D-003)",
            )

    def check_speech_fields(self) -> None:
        category = self.raw.get("category")
        transcript = self.raw.get("transcript")
        if category in SPEECH_CATEGORIES:
            if not isinstance(transcript, str) or not transcript.strip():
                self.error("transcript", f"category '{category}' needs a reference transcript")
        elif transcript not in (None, ""):
            self.error("transcript", f"category '{category}' has no speech; drop the transcript")

    def check_music_fields(self) -> None:
        category = self.raw.get("category")
        music_type = self.raw.get("music_type")
        snr_db = self.raw.get("snr_db")
        spec = CATEGORIES.get(category) if isinstance(category, str) else None
        has_music = bool(spec and spec.has_music is True)
        music_unknown = bool(spec and spec.has_music is None)
        if has_music:
            if not isinstance(music_type, str) or not music_type.strip():
                self.error("music_type", f"category '{category}' needs a music_type")
        elif not music_unknown and music_type not in (None, ""):
            self.error("music_type", f"category '{category}' has no music; drop music_type")

        if category in MIXED_CATEGORIES:
            if not _is_number(snr_db):
                self.error("snr_db", f"category '{category}' needs the mixing SNR in dB")
            elif not SNR_RANGE[0] <= float(snr_db) <= SNR_RANGE[1]:
                self.error(
                    "snr_db",
                    f"{_format_number(float(snr_db))} dB is outside "
                    f"{SNR_RANGE[0]:g}..{SNR_RANGE[1]:g} dB",
                )
        elif snr_db is not None:
            self.error(
                "snr_db",
                f"category '{category}' is not a mix; drop snr_db rather than guess a SNR",
            )

    def check_speakers(self) -> None:
        category = self.raw.get("category")
        speakers = self.raw.get("speakers")
        if not _is_number(speakers) or int(speakers) != speakers:
            self.error("speakers", "must be an integer")
            return
        speakers = int(speakers)
        if speakers < 0:
            self.error("speakers", "must not be negative")
        elif category in SILENT_CATEGORIES and speakers != 0:
            self.error("speakers", f"category '{category}' has no speakers; expected 0")
        elif category in SPEECH_CATEGORIES and speakers < 1:
            self.error("speakers", f"category '{category}' needs at least one speaker")
        elif category == "conversation" and speakers < 2:
            self.error("speakers", "a conversation clip needs at least two speakers")

    def check_extras(self) -> None:
        recipe = self.raw.get("recipe")
        if recipe is not None and not isinstance(recipe, dict):
            self.error("recipe", "must be an object when present")
        notes = self.raw.get("notes")
        if notes is not None and not isinstance(notes, str):
            self.error("notes", "must be a string when present")

    def run(self) -> list[Issue]:
        self.require_fields()
        if not isinstance(self.raw, dict) or self.issues:
            # A field is missing: further rules would only repeat the same complaint.
            return self.issues
        self.check_id()
        self.check_category_and_language()
        self.check_duration()
        self.check_format()
        self.check_provenance()
        self.check_path()
        self.check_speech_fields()
        self.check_music_fields()
        self.check_speakers()
        self.check_extras()
        return self.issues


def _build_clip(raw: dict[str, Any]) -> Clip:
    return Clip(
        id=raw["id"],
        path=raw["path"],
        category=raw["category"],
        language=raw["language"],
        duration_s=float(raw["duration_s"]),
        sample_rate=int(raw["sample_rate"]),
        channels=int(raw["channels"]),
        source_url=raw["source_url"],
        license=raw["license"],
        checksum_sha256=raw["checksum_sha256"],
        speakers=int(raw["speakers"]),
        transcript=raw.get("transcript") or None,
        music_type=raw.get("music_type") or None,
        snr_db=float(raw["snr_db"]) if raw.get("snr_db") is not None else None,
        source_ids=tuple(raw.get("source_ids") or ()),
        recipe=raw.get("recipe") or {},
        notes=raw.get("notes") or "",
    )


def _stats(clips: list[Clip]) -> Stats:
    counts = {category.name: 0 for category in CATEGORY_LIST}
    languages: dict[str, int] = {language: 0 for language in LANGUAGES}
    for clip in clips:
        counts[clip.category] += 1
        languages[clip.language] += 1
    durations = [clip.duration_s for clip in clips]
    return Stats(
        counts=counts,
        languages=languages,
        total_duration_s=round(sum(durations), 3),
        shortest_s=min(durations) if durations else 0.0,
        longest_s=max(durations) if durations else 0.0,
    )


def validate_manifest(data: Any, *, strict: bool = False) -> ValidationResult:
    """Validate a parsed manifest. Never raises for bad input — it reports issues.

    Per-clip defects are always errors. Coverage gaps (a category below its target, a
    language with no clips) are warnings while the set is being assembled and become errors
    under `strict`, which is what the finished manifest is checked with.
    """
    issues: list[Issue] = []
    clips: list[Clip] = []

    if not isinstance(data, dict):
        issues.append(Issue("error", "manifest", "", "top level must be a JSON object"))
        return ValidationResult([], issues, _stats([]))

    version = data.get("version")
    if version != SCHEMA_VERSION:
        issues.append(
            Issue("error", "manifest", "version", f"expected schema version {SCHEMA_VERSION}, got {version!r}")
        )

    raw_clips = data.get("clips")
    if not isinstance(raw_clips, list):
        issues.append(Issue("error", "manifest", "clips", "must be a list"))
        return ValidationResult([], issues, _stats([]))
    if not raw_clips:
        issues.append(Issue("error", "manifest", "clips", "the dataset is empty"))
        return ValidationResult([], issues, _stats([]))

    seen: dict[str, int] = {}
    for index, raw in enumerate(raw_clips):
        clip_issues = _Checker(raw, index).run()
        issues.extend(clip_issues)
        if any(issue.level == "error" for issue in clip_issues):
            continue
        clip = _build_clip(raw)
        if clip.id in seen:
            issues.append(
                Issue("error", f"clips[{index}] ({clip.id})", "id", f"duplicate of clips[{seen[clip.id]}]")
            )
            continue
        seen[clip.id] = index
        clips.append(clip)

    # Cross-clip rules only make sense once every clip is individually sound.
    stats = _stats(clips)
    if not issues:
        level = "error" if strict else "warning"
        for category in CATEGORY_LIST:
            if category.target is None:
                continue
            count = stats.counts[category.name]
            if count != category.target:
                issues.append(
                    Issue(
                        level,
                        "manifest",
                        "clips",
                        f"category '{category.name}' has {count} clip(s), target is {category.target}",
                    )
                )
        for language in SPOKEN_LANGUAGES:
            if stats.languages[language] == 0:
                issues.append(
                    Issue(level, "manifest", "clips", f"no '{language}' clips: both languages are required")
                )

    return ValidationResult(clips, issues, stats)


def load_manifest(path: str | Path, *, strict: bool = False) -> ValidationResult:
    """Read and validate a manifest file."""
    file = Path(path)
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return ValidationResult([], [Issue("error", str(file), "", "no such file")], _stats([]))
    except json.JSONDecodeError as exc:
        return ValidationResult(
            [], [Issue("error", str(file), "", f"invalid JSON: {exc.msg} (line {exc.lineno})")], _stats([])
        )
    return validate_manifest(raw, strict=strict)


def format_matrix(stats: Stats) -> str:
    """The coverage matrix, one row per category, with count vs. target."""
    width = max(len(category.name) for category in CATEGORY_LIST)
    lines = ["category" + " " * (width - 8) + "  count  target  status"]
    for category in CATEGORY_LIST:
        count = stats.counts[category.name]
        if category.target is None:
            lines.append(f"{category.name:<{width}}  {count:>5}  {'any':>6}  -")
            continue
        status = "ok" if count == category.target else "MISSING"
        lines.append(f"{category.name:<{width}}  {count:>5}  {category.target:>6}  {status}")
    lines.append("")
    lines.append(
        f"total: {stats.total} clips, {stats.total_duration_s / 60:.1f} min "
        f"(shortest {stats.shortest_s:g} s, longest {stats.longest_s:g} s)"
    )
    languages = ", ".join(
        f"{language}={count}" for language, count in stats.languages.items() if count
    )
    lines.append(f"languages: {languages or 'none'}")
    return "\n".join(lines)
