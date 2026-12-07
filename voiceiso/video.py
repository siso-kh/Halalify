"""The video path: clean the audio, leave the picture alone.

A phone clip is a container around two streams that have nothing to do with each other. Only the
audio goes through the pipeline; the video is carried across untouched with ``-c:v copy``, which
moves the encoded packets (not the decoded frames) into the new container. A test proves this by
hashing every video packet in the source and in the output and comparing the lists.

Two timing rules keep the result in sync:

* **no offset** — both inputs are mapped without ``-itsoffset`` and without ``-copyts``, so the
  audio we produced starts at 0 exactly where it was decoded from.
* **no trimming** — ``-shortest`` is deliberately absent. A clip whose audio runs a frame past the
  last picture keeps all of its audio; the audio is the thing being fixed, and silently cutting it
  would change its duration behind the user's back.

The container picks the audio codec it can actually carry (AAC for the mp4/mov family, Opus for
webm), at a speech-friendly bit rate. The write lands on ``<destination>.part`` and is renamed into
place only when ffmpeg exits cleanly, so a cancelled or failed run never leaves a half-muxed file
where the app expects a finished one.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .audio.ffmpeg import ffmpeg, ffprobe
from .errors import CorruptInput, UnsupportedInput, VoiceIsoError
from .output import DEFAULT_BIT_DEPTH, encode

#: Containers we can write. They are the usual homes for the accepted video inputs.
SUPPORTED_VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".webm"}
#: The muxer to name explicitly: `<destination>.part` has no usable extension of its own.
VIDEO_MUXERS = {".mp4": "mp4", ".m4v": "mp4", ".mov": "mov", ".webm": "webm"}
#: Audio codec per container. Webm cannot carry AAC; the mp4 family prefers it.
VIDEO_AUDIO_CODECS = {".mp4": "aac", ".m4v": "aac", ".mov": "aac", ".webm": "libopus"}
#: 128 kbps mono is enough that the remux adds no artefact the separator did not already decide.
REMUX_AUDIO_BITRATE_KBPS = 128


class RemuxError(VoiceIsoError):
    """ffmpeg could not put the processed audio back beside the picture."""

    exit_code = 3


def _last_line(raw: bytes) -> str:
    text = raw.decode("utf-8", "replace")
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else "unknown remux error"


def _streams(path: Path) -> list[dict]:
    cmd = [
        str(ffprobe()),
        "-v", "error",
        "-print_format", "json",
        "-show_streams",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise CorruptInput(f"{path.name}: probing timed out") from None
    if result.returncode != 0:
        raise CorruptInput(f"{path.name} cannot be read: {_last_line(result.stderr)}")
    try:
        return (json.loads(result.stdout) or {}).get("streams") or []
    except json.JSONDecodeError:
        raise CorruptInput(f"{path.name} cannot be read: invalid metadata") from None


def has_video_stream(path: str | Path) -> bool:
    """True when the file holds a real picture (cover art in an mp3 does not count)."""
    return any(
        stream.get("codec_type") == "video"
        and not (stream.get("disposition") or {}).get("attached_pic")
        for stream in _streams(Path(path))
    )


def audio_codec_for(destination: str | Path) -> str:
    """The audio codec a destination container can carry."""
    suffix = Path(destination).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_SUFFIXES:
        raise UnsupportedInput(
            f"{suffix or 'no extension'} is not a video container; "
            f"expected one of: {', '.join(sorted(SUPPORTED_VIDEO_SUFFIXES))}"
        )
    return VIDEO_AUDIO_CODECS[suffix]


def remux(
    video_source: str | Path,
    audio_source: str | Path,
    destination: str | Path,
    *,
    audio_codec: str | None = None,
    bitrate_kbps: int = REMUX_AUDIO_BITRATE_KBPS,
) -> Path:
    """Write `video_source`'s picture with `audio_source`'s sound to `destination`, atomically."""
    video = Path(video_source)
    audio = Path(audio_source)
    dest = Path(destination)

    for path in (video, audio):
        if not path.is_file():
            raise CorruptInput(f"no such file: {path}")
    if not has_video_stream(video):
        raise UnsupportedInput(f"{video.name} has no video stream to keep")

    suffix = dest.suffix.lower()
    codec = audio_codec or audio_codec_for(dest)
    if bitrate_kbps <= 0:
        raise RemuxError(f"bit rate must be positive, got {bitrate_kbps}")

    part = dest.with_name(dest.name + ".part")
    cmd = [
        str(ffmpeg()),
        "-v", "error",
        "-nostdin",
        "-hide_banner",
        "-y",
        "-i", str(video),
        "-i", str(audio),
        "-map", "0:v:0",  # the picture, copied packet for packet
        "-map", "1:a:0",  # our audio, replacing whatever the camera recorded
        "-c:v", "copy",
        "-c:a", codec,
        "-b:a", f"{bitrate_kbps}k",
        "-ac", "1",
        "-map_metadata", "0",  # rotation, capture date and the rest stay with the picture
        "-f", VIDEO_MUXERS[suffix],
        str(part),
    ]
    try:
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=3_600)
        except subprocess.TimeoutExpired:
            raise RemuxError(f"{dest.name}: remuxing timed out") from None
        if result.returncode != 0:
            raise RemuxError(f"{dest.name} could not be written: {_last_line(result.stderr)}")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def remux_samples(
    samples: np.ndarray,
    sample_rate: int,
    video_source: str | Path,
    destination: str | Path,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    bitrate_kbps: int = REMUX_AUDIO_BITRATE_KBPS,
) -> Path:
    """Put a processed in-memory stream beside `video_source`'s picture.

    The stream is spooled to a 16-bit WAV next to the destination (a whole film's audio is still
    small) so the encoder — not this module — owns the sample conversion, and the temporary file is
    removed whether the remux succeeds or not.
    """
    dest = Path(destination)
    handle, name = tempfile.mkstemp(
        prefix=".voiceiso-audio-", suffix=".wav", dir=str(dest.parent or Path("."))
    )
    os.close(handle)
    spool = Path(name)
    try:
        encode(samples, sample_rate, spool, bit_depth=bit_depth)
        return remux(video_source, spool, dest, bitrate_kbps=bitrate_kbps)
    finally:
        spool.unlink(missing_ok=True)
