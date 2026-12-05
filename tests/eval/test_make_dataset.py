"""T1 step 1.7: the orchestrator runs the real stage entry points in order and stops on failure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from eval import make_dataset
from eval.fetch import FetchError

STAGE_MODULES = ("fetch", "speech_bank", "music", "mix", "build_manifest", "report")


def patch_stages(monkeypatch: pytest.MonkeyPatch, *, failing: str | None = None) -> list[tuple[str, list[str]]]:
    """Replace every stage's CLI with a recorder; `failing` returns exit code 1."""
    calls: list[tuple[str, list[str]]] = []
    for name in STAGE_MODULES:
        module = getattr(make_dataset, name)

        def fake(argv: list[str], _name: str = name) -> int:
            calls.append((_name, list(argv)))
            return 1 if _name == failing else 0

        monkeypatch.setattr(module, "main", fake)
    return calls


def test_stages_run_in_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = patch_stages(monkeypatch)
    timings = make_dataset.run(tmp_path, progress=False)
    assert [name for name, _ in calls] == list(STAGE_MODULES)
    assert [name for name, _ in timings] == list(STAGE_MODULES)
    assert all(seconds >= 0 for _, seconds in timings)


def test_every_stage_receives_the_data_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = patch_stages(monkeypatch)
    make_dataset.run(tmp_path, progress=False)
    for name, argv in calls:
        assert "--data-dir" in argv, name
        assert str(tmp_path) in argv, name


def test_a_failing_stage_stops_the_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = patch_stages(monkeypatch, failing="mix")
    with pytest.raises(FetchError, match="stage 'mix'"):
        make_dataset.run(tmp_path, progress=False)
    names = [name for name, _ in calls]
    assert names == ["fetch", "speech_bank", "music", "mix"]
    assert "manifest" not in names  # a half-built set must never reach the manifest


def test_skip_fetch_leaves_the_network_alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = patch_stages(monkeypatch)
    make_dataset.run(tmp_path, skip_fetch=True, progress=False)
    assert "fetch" not in [name for name, _ in calls]


def test_no_report_stops_before_the_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = patch_stages(monkeypatch)
    make_dataset.run(tmp_path, make_report=False, progress=False)
    assert "report" not in [name for name, _ in calls]


def test_force_and_quiet_are_passed_to_the_generators(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = patch_stages(monkeypatch)
    make_dataset.run(tmp_path, force=True, progress=False)
    by_name = dict(calls)
    for name in ("speech_bank", "music", "mix"):
        assert "--force" in by_name[name], name
    assert "--quiet" in by_name["speech_bank"]


def test_manifest_stage_is_strict(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = patch_stages(monkeypatch)
    make_dataset.run(tmp_path, progress=False)
    assert "--strict" in dict(calls)["build_manifest"]


def test_cli_reports_a_failed_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_stages(monkeypatch, failing="fetch")
    code = make_dataset.main(["--data-dir", str(tmp_path), "--quiet"])
    assert code == 1
    assert "stage 'fetch' failed" in capsys.readouterr().err


def test_cli_green_run_is_quiet_and_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_stages(monkeypatch)
    assert make_dataset.main(["--data-dir", str(tmp_path), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "stage(s) in" in out
