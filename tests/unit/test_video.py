"""The video path: our audio, and the camera's picture copied byte for byte."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from voiceiso import video
from voiceiso.audio.decode import decode
from voiceiso.audio.ffmpeg import ffprobe
from voiceiso.errors import CorruptInput, UnsupportedInput
from voiceiso.output import inspect_output

#: One AAC frame at 48 kHz. The remuxed track may differ by one frame of codec padding.
AAC_FRAME_S = 1024 / 48_000


def _probe_json(path, *args: str) -> dict:
    cmd = [str(ffprobe()), "-v", "error", *args, "-print_format", "json", str(path)]
    result = subprocess.run(cmd, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return json.loads(result.stdout)


def _video_packet_hashes(path) -> list[str]:
    data = _probe_json(path, "-select_streams", "v:0", "-show_packets", "-show_data_hash", "md5")
    return [packet["data_hash"] for packet in data["packets"]]


def _stream(path, kind: str) -> dict:
    streams = _probe_json(path, "-show_streams")["streams"]
    return next(stream for stream in streams if stream["codec_type"] == kind)


def test_video_stream_is_byte_identical_and_audio_duration_matches(
    video_with_audio, tmp_path
) -> None:
    processed = decode(video_with_audio) * 0.5
    destination = tmp_path / "cleaned.mp4"

    video.remux_samples(processed, 48_000, video_with_audio, destination)

    source_hashes = _video_packet_hashes(video_with_audio)
    output_hashes = _video_packet_hashes(destination)
    assert source_hashes, "the fixture must have video packets"
    assert output_hashes == source_hashes  # identical payload, not a re-encode

    source_video = _stream(video_with_audio, "video")
    output_video = _stream(destination, "video")
    assert output_video["codec_name"] == source_video["codec_name"]
    assert output_video["width"] == source_video["width"]
    assert output_video["height"] == source_video["height"]
    assert output_video["nb_frames"] == source_video["nb_frames"]

    audio = _stream(destination, "audio")
    assert audio["codec_name"] == "aac"
    assert audio["channels"] == 1
    assert int(audio["sample_rate"]) == 48_000
    # Audio offset 0: it starts with the first picture, not a frame later.
    assert float(audio["start_time"]) == pytest.approx(0.0, abs=1e-6)
    assert float(audio["duration"]) == pytest.approx(
        len(processed) / 48_000, abs=AAC_FRAME_S
    )


def test_the_original_sound_is_replaced(video_with_audio, tmp_path) -> None:
    source_samples = decode(video_with_audio)
    assert np.max(np.abs(source_samples)) > 0.1  # the fixture is audible

    destination = tmp_path / "silent.mp4"
    video.remux_samples(np.zeros(source_samples.size, np.float32), 48_000, video_with_audio, destination)

    cleaned = decode(destination)
    assert cleaned.size == pytest.approx(source_samples.size, abs=2_048)
    assert np.max(np.abs(cleaned)) < 1e-3

    # ...and the picture is still moving: the audio was replaced, not the file.
    assert _video_packet_hashes(destination) == _video_packet_hashes(video_with_audio)


def test_a_muted_video_gets_our_audio(video_without_audio, tmp_path) -> None:
    samples = np.full(48_000, 0.25, dtype=np.float32)
    destination = tmp_path / "with_audio.mp4"

    video.remux_samples(samples, 48_000, video_without_audio, destination)

    assert inspect_output(destination).duration_s == pytest.approx(1.0, abs=2 * AAC_FRAME_S)
    assert _video_packet_hashes(destination) == _video_packet_hashes(video_without_audio)


def test_webm_destination_carries_opus(webm_with_audio, tmp_path) -> None:
    processed = decode(webm_with_audio) * 0.5
    destination = tmp_path / "cleaned.webm"

    video.remux_samples(processed, 48_000, webm_with_audio, destination)

    assert _stream(destination, "audio")["codec_name"] == "opus"
    assert _video_packet_hashes(destination) == _video_packet_hashes(webm_with_audio)
    # Matroska streams need not carry a duration tag, so measure the audio that is actually there.
    # Opus pads to 20 ms frames, so allow a little more than one AAC frame.
    assert decode(destination).size == pytest.approx(len(processed), abs=0.05 * 48_000)


def test_a_source_without_picture_is_refused(sine48k, tmp_path) -> None:
    with pytest.raises(UnsupportedInput, match="no video stream"):
        video.remux(sine48k, sine48k, tmp_path / "out.mp4")
    assert not (tmp_path / "out.mp4").exists()


def test_a_non_video_destination_is_refused(video_with_audio, tmp_path) -> None:
    with pytest.raises(UnsupportedInput, match="not a video container"):
        video.remux(video_with_audio, video_with_audio, tmp_path / "out.wav")


def test_a_failed_remux_leaves_nothing_behind(video_with_audio, tmp_path, garbage_file) -> None:
    destination = tmp_path / "out.mp4"
    with pytest.raises(video.RemuxError):
        video.remux(video_with_audio, garbage_file, destination)
    assert not destination.exists()
    assert list(tmp_path.glob("*.part")) == []


def test_missing_inputs_are_reported(video_with_audio, tmp_path) -> None:
    with pytest.raises(CorruptInput, match="no such file"):
        video.remux(tmp_path / "absent.mp4", video_with_audio, tmp_path / "out.mp4")
