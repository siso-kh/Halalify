"""Listening exports and the blind key (T2 step 2.5).

The work statement's 90 % blind-listening criterion is human, so the harness's job is to hand over
audio that can be judged without the judge knowing the answer. Two consequences:

* the files are named `A.wav` and `B.wav`, never `input`/`output` — a named file makes the test
  worthless, because the listener knows which one is "the fixed one" before pressing play;
* the mapping is written to `blind_key.json` next to the audio, seeded per run so the same run
  always produces the same layout while different runs do not repeat it.

`residual.wav` is what the pipeline removed (`input − output`) so a listener can hear whether the
voice is bleeding into the "music" that was taken out, and `music_ref.wav` is the bed the mixer
actually used, so "the music is gone" can be compared against the music itself.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .fetch import FetchError, resolve_data_dir
from .mix import enforce_peak, write_clip
from .music import load_index as load_music_index
from .pipeline import Pipeline, clip_path, load_clip

BLIND_KEY = "blind_key.json"
INPUT = "input"
OUTPUT = "output"


def blind_mapping(clip_ids: Sequence[str], *, seed: int = 7) -> dict[str, dict[str, str]]:
    """A seeded bijection per clip: which of A/B is the input and which is the output."""
    rng = random.Random(seed)
    mapping: dict[str, dict[str, str]] = {}
    for clip_id in clip_ids:
        input_is_a = rng.random() < 0.5
        mapping[clip_id] = {
            "A": INPUT if input_is_a else OUTPUT,
            "B": OUTPUT if input_is_a else INPUT,
        }
    return mapping


def _residual(source: np.ndarray, output: np.ndarray) -> np.ndarray:
    """What was removed, padded or cut to the input's length so the export always lines up."""
    count = len(source)
    if len(output) >= count:
        return (source - output[:count]).astype(np.float32)
    padded = np.zeros(count, dtype=np.float32)
    padded[: len(output)] = output
    return (source - padded).astype(np.float32)


def _music_reference(
    recipe: dict[str, Any], *, data_dir: Path, length: int
) -> np.ndarray | None:
    """The bed this clip was built from, if it can be found and decoded at the clip's rate."""
    bed_id = recipe.get("bed") if isinstance(recipe, dict) else None
    if not bed_id:
        return None
    try:
        beds = load_music_index(data_dir)
    except FetchError:
        return None
    entry = next((bed for bed in beds if bed.get("id") == bed_id), None)
    if entry is None:
        return None
    bed_path = Path(entry["path"])
    if "music" in bed_path.parts:
        bed_path = data_dir / "music" / bed_path.name
    if not bed_path.is_file():
        return None
    bed = load_clip(bed_path, int(entry.get("sample_rate") or 48_000))
    if bed.size >= length:
        return bed[:length]
    return np.pad(bed, (0, length - bed.size))


def export_run(
    payload: dict[str, Any],
    *,
    pipeline: Pipeline,
    out_dir: Path,
    data_dir: Path | None = None,
    seed: int = 7,
    clips: Sequence[str] | None = None,
) -> list[Path]:
    """Write `ab/<clip>/{A,B,residual,music_ref}.wav` and `blind_key.json`. Returns the files written."""
    root = data_dir if data_dir is not None else resolve_data_dir(None)
    wanted = set(clips) if clips else None
    rows = [row for row in payload.get("clips", []) if wanted is None or row["id"] in wanted]
    if not rows:
        raise FetchError("no clips to export")

    mapping = blind_mapping([row["id"] for row in rows], seed=seed)
    written: list[Path] = []
    for row in rows:
        sample_rate = int(row["sample_rate"])
        source = load_clip(clip_path(row, root), sample_rate)
        output = np.asarray(pipeline.run(source, sample_rate), dtype=np.float32)
        directory = out_dir / "ab" / row["id"]
        directory.mkdir(parents=True, exist_ok=True)

        input_is_a = mapping[row["id"]]["A"] == INPUT
        write_clip(directory / ("A.wav" if input_is_a else "B.wav"), source, sample_rate)
        write_clip(directory / ("B.wav" if input_is_a else "A.wav"), output, sample_rate)
        # A residual can exceed full scale (input and output add up), so it is peak-limited for the
        # listen only; the numbers in results.json come from the unmodified signals.
        write_clip(directory / "residual.wav", enforce_peak(_residual(source, output))[0], sample_rate)
        written.extend(sorted(directory.glob("*.wav")))

        reference = _music_reference(row.get("recipe") or {}, data_dir=root, length=len(source))
        if reference is not None:
            write_clip(directory / "music_ref.wav", reference, sample_rate)
            written.append(directory / "music_ref.wav")

    key = {
        "seed": seed,
        "note": "A/B are shuffled per clip; this file is the key. Do not open it before listening.",
        "mapping": mapping,
    }
    key_path = out_dir / BLIND_KEY
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written.append(key_path)
    return written
