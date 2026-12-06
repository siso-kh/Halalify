"""T2 step 2.5: the A/B export must not leak its own answer."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval.ab_export import BLIND_KEY, blind_mapping, export_run
from eval.pipeline import GainSeparator, Passthrough

SR = 16_000


def write_wav(path: Path, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = int(seconds * SR)
    samples = 0.2 * np.sin(2 * np.pi * 330.0 * np.arange(count) / SR)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(np.round(samples * 32767).astype("<i2").tobytes())
    return path


def payload_for(tmp_path: Path, clip_ids: tuple[str, ...] = ("lec-en-01", "mus-nn-01")) -> dict[str, Any]:
    data_dir = tmp_path / "data"
    rows = []
    for clip_id in clip_ids:
        write_wav(data_dir / "mixes" / f"{clip_id}.wav")
        rows.append(
            {
                "id": clip_id,
                "category": "lecture-music",
                "language": "en",
                "path": f"eval/data/mixes/{clip_id}.wav",
                "sample_rate": SR,
                "duration_s": 1.0,
                "level_change_db": 0.0,
                "recipe": {},
            }
        )
    return {"run_id": "test", "config": {}, "clips": rows}


def test_mapping_is_a_bijection_per_clip() -> None:
    mapping = blind_mapping(["a", "b", "c", "d"], seed=7)
    for labels in mapping.values():
        assert sorted(labels.values()) == ["input", "output"]


def test_mapping_is_seeded_and_mixed() -> None:
    first = blind_mapping([f"clip-{index}" for index in range(20)], seed=7)
    assert first == blind_mapping([f"clip-{index}" for index in range(20)], seed=7)
    layouts = {labels["A"] for labels in first.values()}
    assert layouts == {"input", "output"}  # not all one way round
    assert first != blind_mapping([f"clip-{index}" for index in range(20)], seed=8)


def test_exported_filenames_do_not_reveal_the_answer(tmp_path: Path) -> None:
    payload = payload_for(tmp_path)
    files = export_run(
        payload, pipeline=Passthrough(), out_dir=tmp_path / "run", data_dir=tmp_path / "data"
    )
    names = {path.name for path in files}
    assert {"A.wav", "B.wav", "residual.wav", BLIND_KEY} <= names
    assert not {"input.wav", "output.wav"} & names


def test_key_written_separately_and_matches_the_files(tmp_path: Path) -> None:
    payload = payload_for(tmp_path)
    out_dir = tmp_path / "run"
    export_run(payload, pipeline=Passthrough(), out_dir=out_dir, data_dir=tmp_path / "data", seed=3)
    key = json.loads((out_dir / BLIND_KEY).read_text(encoding="utf-8"))
    assert key["seed"] == 3
    assert set(key["mapping"]) == {"lec-en-01", "mus-nn-01"}
    for clip_id in key["mapping"]:
        assert (out_dir / "ab" / clip_id / "A.wav").is_file()


def test_a_gain_separator_makes_A_and_B_audibly_different(tmp_path: Path) -> None:
    payload = payload_for(tmp_path, ("lec-en-01",))
    out_dir = tmp_path / "run"
    export_run(
        payload,
        pipeline=GainSeparator(gain_db=-12.0),
        out_dir=out_dir,
        data_dir=tmp_path / "data",
    )
    levels = {}
    for label in ("A", "B"):
        with wave.open(str(out_dir / "ab" / "lec-en-01" / f"{label}.wav"), "rb") as handle:
            frames = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
        levels[label] = float(np.sqrt(np.mean(frames.astype(np.float64) ** 2)))
    # One of the two is the input, the other is 12 dB quieter: the ratio must be ~4x in amplitude.
    ratio = max(levels.values()) / min(levels.values())
    assert ratio == pytest.approx(4.0, rel=0.05)
