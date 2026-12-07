"""Steps 4.8/4.9: the commands a user actually types, and what they see when it goes wrong.

Every test drives `main()` — argument parsing, exit codes and all — with a deterministic separator,
so the CLI is exercised without downloading weights or installing torch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from voiceiso.cli import main
from voiceiso.models.base import SeparatorSpec
from voiceiso.output import inspect_output

SR = 48_000


class IdentitySeparator:
    """What a perfect separator would do: hand the audio back unchanged."""

    spec = SeparatorSpec(name="fake-identity", version="1", note="cli test separator")

    def reset(self) -> None:
        pass

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        return np.asarray(chunk, dtype=np.float32).copy()


def _run(source, destination: Path, *extra: str) -> int:
    return main(["run", str(source), "-o", str(destination), *extra], separator=IdentitySeparator())


# --- golden paths ----------------------------------------------------------------------------


def test_run_human_output_names_the_file_and_preset(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "cleaned.wav"
    assert _run(sine48k, destination) == 0

    captured = capsys.readouterr()
    assert "wrote" in captured.out
    assert str(destination) in captured.out
    assert "balanced" in captured.out
    assert captured.err.startswith("[")  # the human progress line

    info = inspect_output(destination)
    assert info.sample_rate == SR
    assert info.duration_s == pytest.approx(1.0, abs=0.01)


def test_run_json_summary_parses(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "cleaned.wav"
    assert _run(sine48k, destination, "--json") == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["input"] == str(sine48k)
    assert payload["output"] == str(destination)
    assert payload["preset"] == "balanced"
    assert payload["preset_version"] == 1
    assert payload["model"] == "fake-identity:1"
    assert payload["sample_rate"] == SR
    assert payload["sample_count"] == 48_000
    assert payload["duration_s"] == pytest.approx(1.0, abs=1e-6)
    assert payload["chunks"] == 1
    assert payload["output_info"]["codec"] == "pcm_s16le"
    assert payload["output_info"]["channels"] == 1
    assert payload["output_info"]["duration_s"] == pytest.approx(1.0, abs=0.01)


def test_json_summary_keeps_progress_off_stdout(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A caller doing `voiceiso run ... --json | jq` must not get progress lines mixed in."""
    assert _run(sine48k, tmp_path / "cleaned.wav", "--json", "--progress", "json") == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)  # stdout is exactly one JSON document
    assert payload["preset"] == "balanced"
    events = [json.loads(line) for line in captured.err.splitlines()]
    assert [event["event"] for event in events] == ["chunk", "done"]


def test_compare_reports_both_sides_and_writes_the_ab_file(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cleaned = tmp_path / "cleaned.wav"
    assert _run(sine48k, cleaned) == 0
    capsys.readouterr()

    ab = tmp_path / "ab.wav"
    assert main(["compare", str(sine48k), str(cleaned), "-o", str(ab), "--segment", "0.5"]) == 0

    out = capsys.readouterr().out
    assert "original:" in out
    assert "cleaned:" in out
    assert "level:" in out
    assert "A/B:" in out
    assert ab.is_file()
    assert inspect_output(ab).duration_s == pytest.approx(2.0, abs=0.01)  # A then B, 1 s each


def test_compare_json_parses(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["compare", str(sine48k), str(sine48k), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["original"]["sample_rate"] == SR
    assert payload["cleaned"]["path"] == str(sine48k)
    assert payload["durations_match"] is True
    assert payload["ab_output"] is None
    assert payload["loudness_delta_lu"] == pytest.approx(0.0, abs=0.1)


# --- error paths (F7: a message, not a traceback) -------------------------------------------


def _assert_clean_failure(code: int, expected: int, err: str, *fragments: str) -> None:
    assert code == expected
    assert err.startswith("error: ")
    assert "Traceback" not in err
    for fragment in fragments:
        assert fragment in err


def test_run_missing_input_exits_4(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = _run(tmp_path / "absent.wav", tmp_path / "out.wav")
    _assert_clean_failure(code, 4, capsys.readouterr().err, "no such file")


def test_run_unsupported_extension_exits_2(
    wrong_extension: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(wrong_extension, tmp_path / "out.wav")
    _assert_clean_failure(code, 2, capsys.readouterr().err, "not supported")


def test_run_corrupt_input_exits_3(
    garbage_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(garbage_file, tmp_path / "out.wav")
    _assert_clean_failure(code, 3, capsys.readouterr().err, ".wav")


def test_run_unknown_preset_lists_the_levels(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(sine48k, tmp_path / "out.wav", "-s", "aggressive")
    _assert_clean_failure(
        code, 2, capsys.readouterr().err, "unknown sensitivity level", "gentle, balanced, strict"
    )


def test_run_refuses_to_replace_a_file_without_overwrite(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "cleaned.wav"
    destination.write_bytes(b"keep me")
    code = _run(sine48k, destination)
    _assert_clean_failure(code, 2, capsys.readouterr().err, "overwrite")
    assert destination.read_bytes() == b"keep me"


def test_run_video_destination_needs_a_video_input(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(sine48k, tmp_path / "cleaned.mp4")
    _assert_clean_failure(code, 2, capsys.readouterr().err, "no video stream")


def test_run_unsupported_output_extension_exits_2(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(sine48k, tmp_path / "cleaned.flac")
    _assert_clean_failure(code, 2, capsys.readouterr().err, "not an output format")


def test_run_unknown_model_is_a_message_not_a_traceback(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["run", str(sine48k), "-o", str(tmp_path / "out.wav"), "--model", "nope"])
    _assert_clean_failure(code, 2, capsys.readouterr().err, "no such model")


def test_compare_missing_file_exits_4(
    sine48k: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["compare", str(sine48k), str(tmp_path / "absent.wav")])
    _assert_clean_failure(code, 4, capsys.readouterr().err, "no such file")
