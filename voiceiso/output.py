"""Encoding the product stream to the destination file.

Two formats, and they differ by more than their container:

* **WAV** is the default because it is lossless and keeps the input's sample rate. The output is
  16-bit PCM (or 24-bit on request): the pipeline works in float32, but a consumer resampling a
  16-bit file versus a 32-bit one is a distinction nobody needs for speech.
* **MP3** exists because the files people carry around are mp3s. It is encoded with `lameenc`
  (a bundled libmp3lame, no ffmpeg shell-out): 128 kbps CBR, mono, at the input rate.

MP3 is a framed codec, so its length is quantised: input is padded with silence up to a whole
1152-sample frame (MPEG-1) and LAME adds one frame of encoder delay at the start. That is a
maximum of two frames — 48 ms at 48 kHz — of container-level difference, never a second, and the
audio itself is not trimmed or resampled. WAV is sample-exact.

Every write lands on ``<destination>.part`` first and is renamed into place only when the encoder
has finished, so a crash or a cancelled run never leaves a half-written file where the app expects
a finished one.
"""

from __future__ import annotations

import json
import os
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import lameenc
import numpy as np

from .audio.ffmpeg import ffprobe
from .errors import CorruptInput, UnsupportedInput, VoiceIsoError

#: What `voiceiso run -o` accepts. The format follows the destination suffix.
SUPPORTED_OUTPUT_SUFFIXES = {".wav", ".mp3"}
#: WAV depth when the caller does not ask for one: 16-bit is what phones and players expect.
DEFAULT_BIT_DEPTH = 16
SUPPORTED_BIT_DEPTHS = (16, 24)
#: MP3 bit rate. 128 kbps mono leaves speech artefacts well below what a phone speaker shows.
DEFAULT_MP3_BITRATE_KBPS = 128
#: MPEG-1 layer III frame: 1152 samples. The quantisation unit for the mp3 container.
MP3_FRAME_SAMPLES = 1152
#: The rates MPEG layer III can carry (MPEG-1, -2 and -2.5 sets). 96 kHz inputs need WAV.
MPEG_SAMPLE_RATES = (8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000)


class EncodeError(VoiceIsoError):
    """The samples handed to the encoder do not describe a mono audio stream."""

    exit_code = 1


@dataclass(frozen=True)
class OutputInfo:
    """What ffprobe says about a file we just wrote. Used by tests and by `--json` summaries."""

    path: Path
    codec: str
    sample_rate: int
    channels: int
    duration_s: float
    bits_per_sample: int | None
    bit_rate: int | None

    def as_dict(self) -> dict[str, object]:
        """The fields a `--json` summary reports, with the path as a string."""
        return {
            "path": str(self.path),
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_s": round(self.duration_s, 6),
            "bits_per_sample": self.bits_per_sample,
            "bit_rate": self.bit_rate,
        }


def _check_samples(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples)
    if audio.ndim != 1:
        raise EncodeError(f"the encoder takes mono audio, got shape {audio.shape}")
    if audio.size == 0:
        raise EncodeError("cannot encode an empty audio stream")
    if not np.all(np.isfinite(audio)):
        raise EncodeError("cannot encode non-finite samples")
    return np.ascontiguousarray(audio, dtype=np.float32)


def _pcm_bytes(samples: np.ndarray, bit_depth: int) -> bytes:
    """Signed little-endian PCM, clipped rather than wrapped at full scale."""
    audio = np.clip(samples, -1.0, 1.0)
    if bit_depth == 16:
        return np.round(audio * 32_767).astype("<i2").tobytes()
    if bit_depth == 24:
        wide = np.round(audio * 8_388_607).astype("<i4")
        # Keep the low three bytes of each little-endian 32-bit word: two's complement survives.
        return wide.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    raise EncodeError(f"WAV bit depth {bit_depth} is not supported; use {SUPPORTED_BIT_DEPTHS}")


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int, bit_depth: int) -> None:
    pcm = _pcm_bytes(samples, bit_depth)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(bit_depth // 8)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)


def _write_mp3(
    path: Path, samples: np.ndarray, sample_rate: int, bitrate_kbps: int
) -> None:
    if sample_rate not in MPEG_SAMPLE_RATES:
        raise UnsupportedInput(
            f"MP3 cannot carry {sample_rate} Hz; use a .wav destination for this input"
        )
    pcm = np.frombuffer(_pcm_bytes(samples, 16), dtype="<i2")
    remainder = pcm.size % MP3_FRAME_SAMPLES
    if remainder:
        pcm = np.concatenate(
            [pcm, np.zeros(MP3_FRAME_SAMPLES - remainder, dtype="<i2")]
        )
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate_kbps)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_out_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_quality(2)
    path.write_bytes(encoder.encode(pcm.tobytes()) + encoder.flush())


def encode(
    samples: np.ndarray,
    sample_rate: int,
    destination: str | Path,
    *,
    bit_depth: int = DEFAULT_BIT_DEPTH,
    bitrate_kbps: int = DEFAULT_MP3_BITRATE_KBPS,
) -> Path:
    """Write mono float samples to `destination` (.wav or .mp3), atomically.

    The suffix picks the format. Nothing appears at `destination` until the write has succeeded;
    on any error the temporary `*.part` file is removed and the destination is left untouched.
    """
    audio = _check_samples(samples)
    if sample_rate <= 0:
        raise EncodeError(f"sample_rate must be positive, got {sample_rate}")
    if bit_depth not in SUPPORTED_BIT_DEPTHS:
        raise EncodeError(f"WAV bit depth {bit_depth} is not supported; use {SUPPORTED_BIT_DEPTHS}")
    if bitrate_kbps <= 0:
        raise EncodeError(f"bit rate must be positive, got {bitrate_kbps}")

    dest = Path(destination)
    suffix = dest.suffix.lower()
    if suffix not in SUPPORTED_OUTPUT_SUFFIXES:
        raise UnsupportedInput(
            f"{suffix or 'no extension'} is not an output format; "
            f"expected one of: {', '.join(sorted(SUPPORTED_OUTPUT_SUFFIXES))}"
        )

    part = dest.with_name(dest.name + ".part")
    try:
        if suffix == ".wav":
            _write_wav(part, audio, sample_rate, bit_depth)
        else:
            _write_mp3(part, audio, sample_rate, bitrate_kbps)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def inspect_output(path: str | Path) -> OutputInfo:
    """Read back what we wrote, with ffprobe, so a test never has to trust the encoder."""
    file = Path(path)
    if not file.is_file():
        raise CorruptInput(f"no such file: {file}")
    cmd = [
        str(ffprobe()),
        "-v", "error",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(file),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=120)
    if result.returncode != 0:
        raise CorruptInput(f"{file.name} cannot be read back")
    data = json.loads(result.stdout)
    streams = data.get("streams") or []
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if audio is None:
        raise CorruptInput(f"{file.name} has no audio stream")
    fmt = data.get("format") or {}
    duration_raw = audio.get("duration") or fmt.get("duration")
    try:
        duration = float(duration_raw)
        sample_rate = int(audio["sample_rate"])
        channels = int(audio["channels"])
    except (KeyError, TypeError, ValueError):
        raise CorruptInput(f"{file.name} has unreadable properties") from None
    bits = audio.get("bits_per_sample") or audio.get("bits_per_raw_sample") or 0
    bit_rate = fmt.get("bit_rate") or audio.get("bit_rate")
    return OutputInfo(
        path=file,
        codec=audio.get("codec_name") or "unknown",
        sample_rate=sample_rate,
        channels=channels,
        duration_s=duration,
        bits_per_sample=int(bits) or None,
        bit_rate=int(bit_rate) if str(bit_rate or "").isdigit() else None,
    )
