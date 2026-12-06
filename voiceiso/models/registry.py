"""One row per separation candidate: how to build it, its weights, its licence (T3 step 3.1).

The benchmark, the app and the licence audit must agree about which model is which, so there is
exactly one list. A row carries:

* how to build the separator (`builder`), or the reason it cannot be built here (`unavailable`);
* the weights file the builder needs — URL, sha256, size — so a download is verifiable and never
  implicit (D-002, D-003);
* a `License` verdict, because "can this ship?" is a product question, not a benchmark column.

A candidate whose weights are missing is **not** dropped: `load()` raises `ModelUnavailable` with
the recorded reason, and `describe()` returns it, so a report can say "not run because …" instead
of quietly comparing two rows and calling it three.

Weights live in `models/` (gitignored) unless `VOICEISO_MODELS_DIR` says otherwise. Nothing here
downloads anything: building a model is a deliberate, recorded step, never something the app does
at run time.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import Separator
from .dsp import DspBaseline
from .htdemucs import WEIGHTS_URL, HtdemucsSeparator

#: Where separator weights live. Gitignored: a checkpoint is not source code.
MODELS_DIR_ENV = "VOICEISO_MODELS_DIR"
DEFAULT_MODELS_DIR = Path("models")

#: The three verdicts the licence audit can reach (D-002).
REDISTRIBUTABLE = "redistributable"
RESEARCH_ONLY = "research-only"
UNKNOWN = "unknown"
VERDICTS = (REDISTRIBUTABLE, RESEARCH_ONLY, UNKNOWN)


class UnknownModel(Exception):
    """No such candidate in the registry."""


class ModelUnavailable(Exception):
    """The candidate is known but cannot be built here, for the recorded reason."""


@dataclass(frozen=True)
class License:
    """A licence verdict with the evidence behind it, so it can be audited later."""

    verdict: str
    summary: str
    source: str
    checked: str

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"licence verdict must be one of {VERDICTS}, got {self.verdict!r}")


@dataclass(frozen=True)
class ModelEntry:
    """One candidate: identity, construction, weights, licence."""

    id: str
    name: str
    kind: str  # dsp | neural
    version: str
    license: License
    builder: Callable[[], Separator] | None = None
    weights_url: str | None = None
    weights_sha256: str | None = None
    weights_bytes: int | None = None
    parameters: int | None = None
    note: str = ""
    unavailable: str | None = None

    @property
    def available(self) -> bool:
        """Buildable here and now: a builder exists, nothing blocks it, and its weights are present."""
        if self.builder is None or self.unavailable is not None:
            return False
        path = self.weights_path()
        return path is None or path.is_file()

    def blocked_reason(self) -> str | None:
        """Why this candidate cannot be built, or None when it can — for a report row."""
        if self.unavailable is not None:
            return self.unavailable
        if self.builder is None:
            return "no builder registered"
        path = self.weights_path()
        if path is not None and not path.is_file():
            return f"weights missing at {path} (fetch {self.weights_url})"
        return None

    def weights_path(self) -> Path | None:
        """Where this candidate's weights belong, or None for a weight-free separator."""
        if self.weights_url is None:
            return None
        return models_dir() / Path(self.weights_url).name


def models_dir() -> Path:
    """The weights directory: `models/` by default, overridable for a run on another disk."""
    override = os.environ.get(MODELS_DIR_ENV)
    return Path(override) if override else DEFAULT_MODELS_DIR


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


_OURS = License(
    verdict=REDISTRIBUTABLE,
    summary="original code in this repository; no third-party weights",
    source="this repository",
    checked="2026-12-06",
)

_HTDEMUCS = License(
    verdict=RESEARCH_ONLY,
    summary=(
        "Demucs v4 code is MIT, but the released htdemucs weights carry no explicit "
        "redistribution grant for commercial use; permitted for this research benchmark only "
        "until the terms are re-checked before shipping (D-002)"
    ),
    source="https://github.com/facebookresearch/demucs (LICENSE) + weights card",
    checked="2026-12-06",
)

#: Evaluation order from the T3 plan: baseline first, then the quality reference, then the
#: optional lighter/heavier candidates. `unavailable` is a first-class outcome, not a failure.
ENTRIES: dict[str, ModelEntry] = {
    entry.id: entry
    for entry in (
        ModelEntry(
            id="dsp-baseline",
            name="DSP spectral gate (C0)",
            kind="dsp",
            version="1",
            license=_OURS,
            builder=DspBaseline,
            parameters=0,
            note="always available; removes stationary beds only",
        ),
        ModelEntry(
            id="htdemucs",
            name="Demucs v4 htdemucs, vocals stem (C1)",
            kind="neural",
            version="4.0.1",
            license=_HTDEMUCS,
            builder=HtdemucsSeparator,
            weights_url=WEIGHTS_URL,
            weights_sha256="8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
            weights_bytes=84_141_911,
            parameters=41_000_000,
            note=(
                "quality reference; 4 stems, only vocals is kept; benchmarked at its 7.8 s "
                "segment rather than the product's 480 ms chunk (D-027)"
            ),
        ),
    )
}


def entries() -> tuple[ModelEntry, ...]:
    """Every candidate, in evaluation order."""
    return tuple(ENTRIES.values())


def available() -> tuple[str, ...]:
    """Ids that can be built on this machine right now."""
    return tuple(entry.id for entry in entries() if entry.available)


def get(name: str) -> ModelEntry:
    """The registry row for `name`; an unknown name lists what does exist."""
    try:
        return ENTRIES[name]
    except KeyError:
        raise UnknownModel(
            f"no such model: {name!r}; known candidates: {', '.join(ENTRIES)}"
        ) from None


def load(name: str) -> Separator:
    """Build the separator for `name`, or explain exactly why it cannot be built here."""
    entry = get(name)
    reason = entry.blocked_reason()
    if reason is not None:
        raise ModelUnavailable(f"{entry.id}: {reason}")
    separator = entry.builder()
    if separator.spec.name != entry.id and not separator.spec.name.startswith(entry.id):
        raise ModelUnavailable(
            f"{entry.id}: builder returned {separator.spec.name!r}, which is not this candidate"
        )
    return separator


def verify_weights(entry: ModelEntry) -> str:
    """Hash the candidate's weights and compare with the recorded digest."""
    path = entry.weights_path()
    if path is None or not path.is_file():
        raise ModelUnavailable(f"{entry.id}: no weights to verify at {path}")
    if entry.weights_sha256 is None:
        raise ModelUnavailable(f"{entry.id}: no sha256 recorded for its weights")
    actual = sha256_file(path)
    if actual != entry.weights_sha256:
        raise ModelUnavailable(
            f"{entry.id}: weights hash mismatch: recorded {entry.weights_sha256}, got {actual}"
        )
    return actual


def describe(name: str) -> dict[str, Any]:
    """A JSON-safe description for a report or a run config."""
    entry = get(name)
    return {
        "id": entry.id,
        "name": entry.name,
        "kind": entry.kind,
        "version": entry.version,
        "available": entry.available,
        "unavailable_reason": entry.blocked_reason(),
        "parameters": entry.parameters,
        "weights_url": entry.weights_url,
        "weights_sha256": entry.weights_sha256,
        "weights_bytes": entry.weights_bytes,
        "weights_present": bool(entry.weights_path() and entry.weights_path().is_file()),
        "license": {
            "verdict": entry.license.verdict,
            "summary": entry.license.summary,
            "source": entry.license.source,
            "checked": entry.license.checked,
        },
        "note": entry.note,
    }
