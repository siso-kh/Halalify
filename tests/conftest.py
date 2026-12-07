"""Deterministic audio fixtures generated on the fly — no binary files in git."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from voiceiso.audio.ffmpeg import ffmpeg


def _ffmpeg(*args: str) -> None:
    result = subprocess.run(
        [str(ffmpeg()), "-v", "error", "-nostdin", "-y", *args],
        capture_output=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode('utf-8', 'replace')}")


def write_wav(
    path: Path,
    *,
    sample_rate: int = 48_000,
    channels: int = 2,
    seconds: float = 1.0,
    freq: float = 440.0,
    amplitude: float = 0.3,
    silent: bool = False,
) -> Path:
    """Write a 16-bit PCM WAV.

    The default signal is a modulated two-tone (speech-like enough for I/O tests): a pure
    sine would hide resampling and level bugs behind its own symmetry.
    """
    n = int(round(sample_rate * seconds))
    t = np.arange(n, dtype=np.float64) / sample_rate
    if silent:
        signal = np.zeros(n)
    else:
        carrier = np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * freq * 2.5 * t)
        envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 3.0 * t)  # slow amplitude modulation
        signal = amplitude * envelope * carrier
    samples = np.clip(signal, -1.0, 1.0)
    pcm = np.round(samples * 32767).astype(np.int16)
    pcm = np.repeat(pcm[:, None], channels, axis=1)

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


@pytest.fixture(scope="session")
def audio_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("audio")
    write_wav(directory / "stereo48k.wav")
    write_wav(directory / "mono16k.wav", sample_rate=16_000, channels=1, seconds=2.0)
    write_wav(directory / "silence.wav", silent=True)
    write_wav(directory / "phone8k.wav", sample_rate=8_000, channels=1, seconds=0.5)
    write_wav(directory / "hi192k.wav", sample_rate=192_000)
    return directory


@pytest.fixture(scope="session")
def sine48k(audio_dir: Path) -> Path:
    return audio_dir / "stereo48k.wav"


@pytest.fixture(scope="session")
def mono16k(audio_dir: Path) -> Path:
    return audio_dir / "mono16k.wav"


@pytest.fixture(scope="session")
def phone_8k(audio_dir: Path) -> Path:
    return audio_dir / "phone8k.wav"


@pytest.fixture(scope="session")
def silence_wav(audio_dir: Path) -> Path:
    return audio_dir / "silence.wav"


@pytest.fixture(scope="session")
def mp3_stereo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("mp3")
    out = directory / "sample.mp3"
    _ffmpeg("-i", str(write_wav(directory / "src.wav")), "-c:a", "libmp3lame", "-q:a", "4", str(out))
    return out


@pytest.fixture(scope="session")
def m4a_stereo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("m4a")
    out = directory / "sample.m4a"
    _ffmpeg("-i", str(write_wav(directory / "src.wav")), "-c:a", "aac", "-b:a", "128k", str(out))
    return out


@pytest.fixture(scope="session")
def webm_with_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("webm") / "clip.webm"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:v", "libvpx", "-c:a", "libopus", "-shortest", str(out),
    )
    return out


@pytest.fixture(scope="session")
def long_mp3(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ten minutes of audio, made by ffmpeg so the decode-memory test costs no disk churn."""
    out = tmp_path_factory.mktemp("long") / "ten_minutes.mp3"
    _ffmpeg(
        "-f", "lavfi", "-i", "sine=frequency=440:duration=600",
        "-c:a", "libmp3lame", "-q:a", "9", str(out),
    )
    return out


@pytest.fixture(scope="session")
def three_channel_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("multi") / "three.wav"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-ac", "3", str(out))
    return out


@pytest.fixture(scope="session")
def video_with_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("video") / "clip.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out),
    )
    return out


@pytest.fixture(scope="session")
def video_without_audio(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("video_silent") / "mute.mp4"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:duration=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out),
    )
    return out


@pytest.fixture
def empty_file(tmp_path: Path) -> Path:
    out = tmp_path / "empty.wav"
    out.write_bytes(b"")
    return out


@pytest.fixture
def garbage_file(tmp_path: Path) -> Path:
    out = tmp_path / "garbage.wav"
    out.write_bytes(b"definitely not a wav file" * 64)
    return out


@pytest.fixture
def wrong_extension(tmp_path: Path) -> Path:
    out = tmp_path / "notes.txt"
    out.write_text("not audio")
    return out
