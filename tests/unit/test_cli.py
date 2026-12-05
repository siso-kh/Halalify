"""CLI behaviour: exit codes and messages the user actually sees."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voiceiso.cli import main


def test_version_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "voiceiso" in capsys.readouterr().out


def test_probe_human_output(sine48k: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["probe", str(sine48k)]) == 0
    out = capsys.readouterr().out
    assert "48000 Hz" in out
    assert "stereo" in out
    assert "samples" in out


def test_probe_json_output(sine48k: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["probe", "--json", str(sine48k)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sample_rate"] == 48_000
    assert payload["sample_count"] == pytest.approx(48_000, abs=480)


def test_missing_input_reports_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["probe", str(tmp_path / "absent.wav")])
    err = capsys.readouterr().err
    assert code == 4
    assert err.startswith("error: ")
    assert "Traceback" not in err


def test_corrupt_input_exit_code(garbage_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["probe", str(garbage_file)]) == 3
    assert capsys.readouterr().err.startswith("error: ")


def test_unsupported_input_exit_code(three_channel_wav: Path) -> None:
    assert main(["probe", str(three_channel_wav)]) == 2
