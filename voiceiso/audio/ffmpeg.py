"""Locating the external binaries we depend on.

Resolution order, first hit wins:
  1. explicit environment override (VOICEISO_FFMPEG / VOICEISO_FFPROBE)
  2. the project-local ``.tools/ffmpeg-*-static/`` download (see scripts/setup_ffmpeg.sh)
  3. ``PATH``
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ..errors import MissingTool

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _local_static(name: str) -> Path | None:
    for candidate in sorted((PROJECT_ROOT / ".tools").glob(f"ffmpeg-*-static/{name}")):
        if candidate.is_file():
            return candidate
    return None


def find(name: str) -> Path:
    override = os.environ.get(f"VOICEISO_{name.upper()}")
    if override:
        path = Path(override)
        if path.is_file():
            return path
        raise MissingTool(f"{name} override does not exist: {path}")

    local = _local_static(name)
    if local is not None:
        return local

    found = shutil.which(name)
    if found:
        return Path(found)

    raise MissingTool(
        f"{name} was not found. Install ffmpeg, or run scripts/setup_ffmpeg.sh to place a "
        f"static build in {PROJECT_ROOT / '.tools'}, or set VOICEISO_{name.upper()}."
    )


def ffmpeg() -> Path:
    return find("ffmpeg")


def ffprobe() -> Path:
    return find("ffprobe")
