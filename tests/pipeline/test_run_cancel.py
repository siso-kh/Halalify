"""Step 4.8: progress a machine can read, and a stop that leaves nothing behind.

The cancellation test drives the real CLI with a deterministic separator: the token is cancelled
from inside the separator after it has seen 40 % of the samples, so the check exercises the actual
cooperative path (poll between model chunks, unwind, report 130) rather than a raised exception.
"""

from __future__ import annotations

import io
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from voiceiso.audio.chunker import ChunkGrid, StreamChunker, Stitcher, stitch
from voiceiso.audio.decode import decoded_seconds
from voiceiso.audio.probe import probe
from voiceiso.cancel import CancelToken, Cancelled
from voiceiso.cli import main
from voiceiso.errors import OutputExists
from voiceiso.models.base import PRODUCT_SAMPLE_RATE, SeparatorSpec
from voiceiso.output import inspect_output
from voiceiso.progress import ProgressReporter
from voiceiso.run import run_file

SR = PRODUCT_SAMPLE_RATE


def _write_wave(path: Path, seconds: float, sample_rate: int = SR) -> Path:
    """A two-tone test call, written as 16-bit PCM."""
    n = int(round(seconds * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    signal = 0.2 * np.sin(2 * np.pi * 220.0 * t) + 0.1 * np.sin(2 * np.pi * 330.0 * t)
    pcm = np.round(np.clip(signal, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path


class CancelsAt:
    """Identity separator that asks for cancellation once it has seen `fraction` of the file."""

    def __init__(self, token: CancelToken, total_samples: int, fraction: float = 0.4) -> None:
        self.token = token
        self.threshold = int(round(fraction * total_samples))
        self.fed = 0
        self.spec = SeparatorSpec(name="fake-cancelling", version="1", note="4.8 test separator")

    def reset(self) -> None:
        """Deliberately not clearing `fed`: the run resets the model per file chunk, and the
        fraction is of the whole file, not of one 10 s window."""

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        self.fed += int(np.asarray(chunk).size)
        if self.fed >= self.threshold:
            self.token.cancel("stopped at 40 %")
        return np.asarray(chunk, dtype=np.float32).copy()


# --- streaming chunker ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("total", "block"),
    [
        (SR * 35 + 7, 1_000),  # odd length, small blocks
        (SR * 35 + 7, 7_777),  # odd blocks across chunk boundaries
        (SR * 10, SR),  # exactly one full window
        (SR * 9, SR),  # shorter than one window
    ],
)
def test_streamed_spans_match_the_static_grid(total: int, block: int) -> None:
    audio = (0.2 * np.random.default_rng(5).standard_normal(total)).astype(np.float32)
    stream = StreamChunker(SR)
    stitcher = Stitcher(total)
    spans: list[tuple[int, int]] = []
    for start in range(0, total, block):
        for span, chunk in stream.feed(audio[start : start + block]):
            spans.append(span)
            stitcher.add(span, chunk)
    for span, chunk in stream.finish():
        spans.append(span)
        stitcher.add(span, chunk)

    grid = ChunkGrid(total)
    assert spans == list(grid.spans())
    assert np.array_equal(stitcher.finish(), stitch(grid, grid.blocks(audio)))


# --- progress -------------------------------------------------------------------------------


def test_json_progress_parses_into_chunk_and_done_events(sine48k, fake_identity, tmp_path) -> None:
    stream = io.StringIO()
    destination = tmp_path / "out.wav"
    run_file(
        sine48k,
        destination,
        separator=fake_identity,
        progress=ProgressReporter(mode="json", stream=stream),
    )

    events = [json.loads(line) for line in stream.getvalue().splitlines()]
    chunk_events = [event for event in events if event["event"] == "chunk"]
    assert chunk_events, "a finished run reports its chunks"
    for event in chunk_events:
        assert set(event) == {"event", "chunk", "processed_s", "total_s", "percent"}
    assert [event["chunk"] for event in chunk_events] == [1]
    assert chunk_events[0]["percent"] == pytest.approx(100.0)
    assert chunk_events[0]["processed_s"] == pytest.approx(1.0, abs=0.01)

    done = events[-1]
    assert done["event"] == "done"
    assert done["output"] == str(destination)
    assert done["chunks"] == len(chunk_events)
    assert done["sample_count"] == 48_000


def test_human_progress_stays_readable(sine48k, fake_identity, tmp_path) -> None:
    stream = io.StringIO()
    run_file(
        sine48k,
        tmp_path / "out.wav",
        separator=fake_identity,
        progress=ProgressReporter(mode="human", stream=stream),
    )
    lines = stream.getvalue().splitlines()
    assert lines[0].startswith("[100.0%]")
    assert lines[-1].startswith("done: ")


# --- cancellation ---------------------------------------------------------------------------


def test_cancelling_at_forty_percent_exits_130_and_leaves_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _write_wave(tmp_path / "call.wav", 35.0)
    destination = tmp_path / "cleaned.wav"
    token = CancelToken()
    total = decoded_seconds(probe(source))
    separator = CancelsAt(token, total)

    code = main(
        ["run", str(source), "-o", str(destination), "--progress", "json"],
        separator=separator,
        cancel=token,
    )

    err = capsys.readouterr().err
    assert code == 130
    assert "stopped at 40 %" in err  # the token's reason reaches the user, not a traceback
    assert "Traceback" not in err

    # No output, no temporary, nothing to mistake for a finished file.
    assert not destination.exists()
    assert list(tmp_path.glob("*.part")) == []
    assert sorted(path.name for path in tmp_path.iterdir()) == ["call.wav"]

    events = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    assert events, "chunks finished before the stop are still reported"
    assert all(event["event"] == "chunk" for event in events)
    assert events[-1]["percent"] < 100.0
    assert 0 < separator.fed / total < 1


def test_a_token_cancelled_up_front_stops_before_decoding(sine48k, fake_identity, tmp_path) -> None:
    token = CancelToken()
    token.cancel("no thanks")
    with pytest.raises(Cancelled, match="no thanks") as exc:
        run_file(sine48k, tmp_path / "out.wav", separator=fake_identity, cancel=token)
    assert exc.value.exit_code == 130
    assert list(tmp_path.iterdir()) == []


# --- the finished run -----------------------------------------------------------------------


def test_a_run_writes_exactly_the_promised_length(sine48k, fake_identity, tmp_path) -> None:
    result = run_file(sine48k, tmp_path / "out.wav", separator=fake_identity)

    assert result.destination.exists()
    assert result.sample_count == 48_000
    info = inspect_output(result.destination)
    assert info.sample_rate == SR
    assert info.duration_s == pytest.approx(48_000 / SR, abs=1e-3)


def test_an_existing_destination_needs_overwrite(sine48k, fake_identity, tmp_path) -> None:
    destination = tmp_path / "out.wav"
    destination.write_bytes(b"keep me")
    with pytest.raises(OutputExists, match="overwrite"):
        run_file(sine48k, destination, separator=fake_identity)
    assert destination.read_bytes() == b"keep me"

    run_file(sine48k, destination, separator=fake_identity, overwrite=True)
    assert inspect_output(destination).duration_s == pytest.approx(1.0, abs=0.01)
