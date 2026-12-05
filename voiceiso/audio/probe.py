"""Input probing and validation.

`probe()` is the single gate every input passes before decoding. It answers: what is this
file, can we decode it, and does its layout fit the Phase 1 contract (mono/stereo, 8-96 kHz,
audio present, non-zero duration)?
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ..errors import CorruptInput, InputNotFound, UnsupportedInput
from .ffmpeg import ffprobe

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".mp4", ".webm"}
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 96_000
SUPPORTED_CHANNELS = {1, 2}


@dataclass(frozen=True)
class AudioInfo:
    path: Path
    container: str
    codec: str
    sample_rate: int
    channels: int
    duration_s: float
    size_bytes: int
    has_video: bool
    video_codec: str | None = None
    bit_rate: int | None = None

    @property
    def sample_count(self) -> int:
        """Number of samples the pipeline must write, so the timeline is preserved (F2)."""
        return round(self.duration_s * self.sample_rate)


def _fail_clean(stderr: bytes | str) -> str:
    text = stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else stderr
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else "unknown decode error"


def probe(path: str | Path) -> AudioInfo:
    """Inspect a file. Raises InputNotFound / CorruptInput / UnsupportedInput."""
    file = Path(path)
    if not file.exists():
        raise InputNotFound(f"no such file: {file}")
    if not file.is_file():
        raise InputNotFound(f"not a file: {file}")

    size = file.stat().st_size
    if size == 0:
        raise CorruptInput(f"{file.name} is empty (0 bytes)")

    suffix = file.suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise UnsupportedInput(
            f"{suffix or 'no extension'} is not supported; "
            f"expected one of: {', '.join(sorted(AUDIO_EXTENSIONS))}"
        )

    cmd = [
        str(ffprobe()),
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(file),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise CorruptInput(f"{file.name}: probing timed out") from None
    if result.returncode != 0:
        raise CorruptInput(f"{file.name} cannot be read: {_fail_clean(result.stderr)}")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        raise CorruptInput(f"{file.name} cannot be read: invalid metadata") from None

    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise UnsupportedInput(f"{file.name} has no audio track")

    video_streams = [
        s
        for s in streams
        if s.get("codec_type") == "video"
        and not (s.get("disposition") or {}).get("attached_pic")
    ]
    video = video_streams[0] if video_streams else None

    try:
        sample_rate = int(audio["sample_rate"])
        channels = int(audio["channels"])
    except (KeyError, TypeError, ValueError):
        raise CorruptInput(f"{file.name} has unreadable audio properties") from None

    duration_raw = audio.get("duration") or fmt.get("duration")
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError):
        raise CorruptInput(f"{file.name} has no readable duration") from None
    if duration <= 0:
        raise CorruptInput(f"{file.name} reports a zero duration")

    if channels not in SUPPORTED_CHANNELS:
        raise UnsupportedInput(
            f"{file.name} has {channels} channels; only mono and stereo are supported"
        )
    if not MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE:
        raise UnsupportedInput(
            f"{file.name} is {sample_rate} Hz; supported range is "
            f"{MIN_SAMPLE_RATE}-{MAX_SAMPLE_RATE} Hz"
        )

    bit_rate = fmt.get("bit_rate") or audio.get("bit_rate")
    return AudioInfo(
        path=file,
        container=(fmt.get("format_name") or suffix.lstrip(".")).split(",")[0],
        codec=audio.get("codec_name") or "unknown",
        sample_rate=sample_rate,
        channels=channels,
        duration_s=duration,
        size_bytes=size,
        has_video=video is not None,
        video_codec=(video or {}).get("codec_name"),
        bit_rate=int(bit_rate) if str(bit_rate or "").isdigit() else None,
    )


def describe(info: AudioInfo) -> str:
    """Human-readable summary used by `voiceiso probe`."""
    lines = [
        f"file:        {info.path.name} ({info.size_bytes / 1024:.1f} KiB)",
        f"container:   {info.container}   codec: {info.codec}",
        f"format:      {info.sample_rate} Hz, "
        f"{'mono' if info.channels == 1 else 'stereo'}, {info.duration_s:.3f} s "
        f"({info.sample_count:,} samples)",
    ]
    if info.has_video:
        lines.append(f"video:       {info.video_codec} (will be remuxed alongside the clean audio)")
    return "\n".join(lines)
