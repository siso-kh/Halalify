"""Decoding: any accepted input becomes the product stream (48 kHz mono float32).

`probe` decides a file is acceptable; this module turns it into the one format everything
downstream assumes. Two properties matter:

* **streaming** — blocks arrive as ffmpeg writes them, so a long file never has to exist in memory
  twice. Ten minutes of phone audio is ~5 MB as an 8 kHz WAV but 115 MB as 48 kHz float32, and the
  app has to run on a phone, so the pipeline gets blocks and only the writer holds the file.
* **someone else's timeline** — nothing is trimmed, normalised or gated here. The input decides the
  length: the output stage pads or trims the final samples to `AudioInfo.sample_count`, so one
  number (what ffprobe reported) fixes the output duration (F2).

Downmixing to mono and resampling happen inside ffmpeg: `-ac 1` uses its standard matrix and
`-ar` its band-limited resampler, which is better than anything we would hand-roll for the 8 kHz
phone recordings the product must accept.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..errors import CorruptInput, MissingTool
from ..models.base import PRODUCT_SAMPLE_RATE
from .ffmpeg import ffmpeg
from .probe import AudioInfo

#: How much audio one yielded block holds. One second is 192 kB of float32: big enough that the
#: per-block overhead disappears, small enough that peak memory is independent of file length.
DECODE_BLOCK_MS = 1_000.0

_BYTES_PER_SAMPLE = 4  # f32le


def _last_line(raw: bytes) -> str:
    text = raw.decode("utf-8", "replace")
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else "unknown decode error"


def build_command(source: str | Path, *, sample_rate: int = PRODUCT_SAMPLE_RATE) -> list[str]:
    """The ffmpeg invocation, exposed so a test can assert the mapping instead of trusting it."""
    return [
        str(ffmpeg()),
        "-v", "error",
        "-nostdin",
        "-hide_banner",
        "-i", str(source),
        "-map", "0:a:0",  # first audio stream; an mp4's video stream is ignored
        "-vn",
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]


def iter_decoded(
    path: str | Path,
    *,
    sample_rate: int = PRODUCT_SAMPLE_RATE,
    block_ms: float = DECODE_BLOCK_MS,
) -> Iterator[np.ndarray]:
    """Yield mono float32 blocks of at most `block_ms` audio, in timeline order.

    Raises `CorruptInput` if ffmpeg fails — including after some blocks were already yielded, so
    callers that stream to disk must write to a temp file (the pipeline does).
    """
    source = Path(path)
    if not source.exists():
        raise CorruptInput(f"no such file: {source}")
    block_samples = max(1, int(round(sample_rate * block_ms / 1000.0)))
    block_bytes = block_samples * _BYTES_PER_SAMPLE

    with tempfile.TemporaryFile() as errlog:
        try:
            proc = subprocess.Popen(
                build_command(source, sample_rate=sample_rate),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errlog,
            )
        except OSError as exc:  # pragma: no cover - find() normally catches this first
            raise MissingTool(f"could not run ffmpeg: {exc}") from None
        pending = b""
        try:
            assert proc.stdout is not None
            while True:
                data = proc.stdout.read(block_bytes)
                if not data:
                    break
                pending += data
                usable = (len(pending) // _BYTES_PER_SAMPLE) * _BYTES_PER_SAMPLE
                if usable:
                    # Copy out of the bytes buffer: the caller may keep the block, and the
                    # next read must not alias it.
                    yield np.frombuffer(pending[:usable], dtype="<f4").astype(np.float32)
                    pending = pending[usable:]
            code = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()

        if code != 0:
            errlog.seek(0)
            raise CorruptInput(f"{source.name} could not be decoded: {_last_line(errlog.read())}")
    # A trailing partial sample is codec framing, not audio: dropped on purpose.


def decode(
    path: str | Path,
    *,
    sample_rate: int = PRODUCT_SAMPLE_RATE,
    block_ms: float = DECODE_BLOCK_MS,
) -> np.ndarray:
    """Whole file as one float32 array. For tests and short clips; the pipeline streams."""
    blocks = list(iter_decoded(path, sample_rate=sample_rate, block_ms=block_ms))
    if not blocks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(blocks)


def decoded_seconds(info: AudioInfo, *, sample_rate: int = PRODUCT_SAMPLE_RATE) -> int:
    """How many samples the product stream must have for this input (F2)."""
    return round(info.duration_s * sample_rate)
