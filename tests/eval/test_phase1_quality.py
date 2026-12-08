"""T4 step 4.10 scaffold: three presets measured, absences said out loud, report deterministic.

The numbers here come from a separator whose answer is arithmetic (`GainSeparator`), so the point
is the wiring — that the product chain is what the harness scores, that each preset's attenuation
lands where the blend says, and that anything unmeasured is written as `not measured`.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from eval import phase1_quality as phase1
from eval.product_pipeline import ProductPipeline, StemCache
from voiceiso.models.base import SeparatorSpec
from voiceiso.presets import PRESET_ORDER
from voiceiso.run import run_file

SR = 48_000


def _write_tone(path: Path, seconds: float, frequency: float, amplitude: float = 0.2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float64) / SR
    pcm = np.round(amplitude * np.sin(2 * np.pi * frequency * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())
    return path


class GainSeparator:
    """A separator with a known answer: everything comes back `gain_db` quieter."""

    spec = SeparatorSpec(name="fake-gain", version="1", note="phase-1 scaffold test separator")

    def __init__(self, gain_db: float = -12.0) -> None:
        self.gain = np.float32(10.0 ** (gain_db / 20.0))

    def reset(self) -> None:
        pass

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        return (np.asarray(chunk, dtype=np.float32) * self.gain).astype(np.float32)


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data"
    _write_tone(data / "mixes" / "mus-nn-01.wav", 2.0, 220.0)
    _write_tone(data / "mixes" / "spch-en-01.wav", 2.0, 300.0)
    clips = [
        {
            "id": "mus-nn-01",
            "path": "eval/data/mixes/mus-nn-01.wav",
            "category": "music-only",
            "language": "none",
            "duration_s": 2.0,
            "sample_rate": SR,
            "channels": 1,
        },
        {
            "id": "spch-en-01",
            "path": "eval/data/mixes/spch-en-01.wav",
            "category": "speech-only",
            "language": "en",
            "duration_s": 2.0,
            "sample_rate": SR,
            "channels": 1,
            "transcript": "one two three",
        },
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "clips": clips}), encoding="utf-8")
    return manifest, data


def _pipeline(preset: str, *, match: bool = False) -> ProductPipeline:
    return ProductPipeline(GainSeparator(), preset, loudness_match=match)


def test_three_presets_run_and_measure_the_expected_attenuation(
    dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, data = dataset
    payloads = phase1.evaluate(
        manifest_path=manifest,
        data_dir=data,
        results_root=tmp_path / "results",
        separator_factory=_pipeline,
        progress=lambda line: None,
    )
    summaries = [phase1.summarise(payload) for payload in payloads]

    assert [summary["preset"] for summary in summaries] == list(PRESET_ORDER)
    for summary in summaries:
        assert summary["clips"] == 2
        assert summary["length_mismatches"] == 0
        assert summary["rtf_median"] is not None

    attenuation = {summary["preset"]: summary["music_attenuation_db"] for summary in summaries}
    # A 12 dB separator blended at 0.65 / 0.85 / 1.0 leaves 1 - 0.75*blend of the level.
    assert attenuation["gentle"] == pytest.approx(5.8, abs=0.7)
    assert attenuation["balanced"] == pytest.approx(8.8, abs=0.7)
    assert attenuation["strict"] == pytest.approx(12.0, abs=0.7)

    # Speech-only clips lose the blended portion too: this is the damage column, not a target.
    speech = {summary["preset"]: summary["speech_change_db"] for summary in summaries}
    assert speech["gentle"] > speech["balanced"] > speech["strict"]


def test_the_report_fills_measured_cells_and_leaves_the_rest_unmeasured(
    dataset: tuple[Path, Path], tmp_path: Path
) -> None:
    manifest, data = dataset
    payloads = phase1.evaluate(
        manifest_path=manifest,
        data_dir=data,
        results_root=tmp_path / "results",
        separator_factory=_pipeline,
        progress=lambda line: None,
    )
    availability = phase1.Availability("htdemucs", None, None, None)
    summaries = [phase1.summarise(payload) for payload in payloads]
    report = phase1.render(summaries, availability)

    assert "measured on this machine" in report
    assert "Generated from 3 harness runs" in report
    assert "three harness runs" not in report
    assert "same `SampleChain` as `voiceiso run`" in report
    assert "| WER delta | ≤ 3 pt | not measured | not measured | not measured | not measured |" in report
    # Balanced measures 8.8 dB against a 20 dB target, so the gate must say so rather than pass.
    assert "missed (balanced" in report
    assert "not measured on device" in report
    assert "| speech preservation |" in report
    strict = next(summary for summary in summaries if summary["preset"] == "strict")
    assert f"{strict['music_attenuation_db']:.1f} dB" in report  # strict's value reaches the table
    assert "may boost at most 6 dB" in report  # the level-match contract is printed, not assumed


def test_loudness_match_is_capped_so_it_cannot_undo_the_removal() -> None:
    """D-029: the delivery match returns the voice's level, but never resurrects an emptied file."""
    audio = (0.2 * np.sin(2 * np.pi * 220.0 * np.arange(10 * SR) / SR)).astype(np.float32)
    matched = ProductPipeline(GainSeparator(), "strict").run(audio, SR)
    unmatched = _pipeline("strict").run(audio, SR)

    def level_db(samples: np.ndarray) -> float:
        return 20.0 * float(np.log10(max(float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))), 1e-6)))

    # The preset's high-pass adds ~0.4 dB at 220 Hz on top of the separator's 12 dB.
    assert level_db(unmatched) - level_db(audio) == pytest.approx(-12.0, abs=0.6)
    # 12 dB were removed and at most 6 may be given back, so the shipped file stays 6 dB down.
    assert level_db(matched) - level_db(audio) == pytest.approx(-6.0, abs=0.6)


def test_the_stem_cache_replays_a_stream_and_counts_what_it_saved() -> None:
    """Exact, not approximate: a second preset gets the identical stem without calling the model."""

    class Counting:
        spec = SeparatorSpec(name="counting", version="1")

        def __init__(self) -> None:
            self.calls = 0

        def reset(self) -> None:
            self.calls += 1  # counted so the test sees the stream restart, not just the calls

        def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
            return (np.asarray(chunk, dtype=np.float32) * np.float32(0.5)).astype(np.float32)

    base = Counting()
    cache = StemCache(base)
    chunks = [np.full(7_680, 0.2, dtype=np.float32), np.full(7_680, -0.3, dtype=np.float32)]

    cache.reset()  # as a stream starts
    first = [cache.separate(chunk, SR) for chunk in chunks]
    assert cache.misses == 2 and cache.hits == 0

    cache.reset()  # the next preset starts the same stream from the beginning
    second = [cache.separate(chunk, SR) for chunk in chunks]
    assert cache.hits == 2 and cache.misses == 2 and len(cache) == 2
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert base.calls == 2  # reset() per stream, separate() only twice: the model ran once per chunk


def test_product_pipeline_keeps_the_length_and_records_its_configuration() -> None:
    pipeline = _pipeline("strict")
    audio = np.zeros(SR * 25 + 7, dtype=np.float32)

    output = pipeline.run(audio, SR)

    assert output.size == audio.size
    assert pipeline.name == "product-strict"
    assert pipeline.spec["preset"] == "strict"
    assert pipeline.spec["blend"] == 1.0
    assert pipeline.spec["loudness_match"] is False
    assert pipeline.spec["max_boost_db"] == 6.0
    assert pipeline.spec["separator"] == "fake-gain:1"


def test_a_scaffold_report_names_every_missing_input(tmp_path: Path) -> None:
    availability = phase1.check_availability(
        tmp_path / "absent.json", tmp_path / "no-data", model="nope"
    )
    report = phase1.render([], availability)

    assert "scaffold" in report
    assert "not measured" in report
    assert "no such model" in report
    assert "no manifest" in report
    assert "python -m eval.make_dataset" in report
    assert "not claimed" not in report and "does not claim it" in report


def test_check_mode_writes_the_scaffold_report_without_weights(tmp_path: Path) -> None:
    destination = tmp_path / "phase1-quality.md"
    code = phase1.main(
        [
            "--check",
            "--quiet",
            "--report",
            str(destination),
            "--manifest",
            str(tmp_path / "absent.json"),
            "--model",
            "nope",
        ]
    )

    assert code == 0
    text = destination.read_text(encoding="utf-8")
    assert "scaffold" in text
    assert "Section 4 targets" in text
    assert "not measured" in text
    # The file must not claim measurements it does not contain: `--check` runs no harness at all.
    assert "No harness run produced this report" in text
    assert "Generated from" not in text
    assert "harness runs" not in text


def test_the_eval_pipeline_runs_the_same_chain_as_the_cli(
    tmp_path: Path,
) -> None:
    """A number from `ProductPipeline` is a number about `voiceiso run`, not about a copy of it."""
    source = _write_tone(tmp_path / "clip.wav", 2.0, 220.0)
    destination = tmp_path / "cleaned.wav"
    run = run_file(source, destination, separator=GainSeparator(-6.0), preset="balanced")

    with wave.open(str(source), "rb") as handle:
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    decoded = raw.astype(np.float32) / 32768.0
    expected = ProductPipeline(GainSeparator(-6.0), "balanced").run(decoded, SR)

    with wave.open(str(destination), "rb") as handle:
        written = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    actual = written.astype(np.float32) / 32768.0

    assert actual.size == expected.size == run.sample_count
    # 16-bit output: the only difference allowed is the encoder's quantisation.
    assert np.max(np.abs(actual - expected)) <= 2e-4


def test_the_report_is_deterministic(dataset: tuple[Path, Path], tmp_path: Path) -> None:
    manifest, data = dataset
    payloads = phase1.evaluate(
        manifest_path=manifest,
        data_dir=data,
        results_root=tmp_path / "results",
        separator_factory=_pipeline,
        presets=("balanced",),
        progress=lambda line: None,
    )
    summaries = [phase1.summarise(payload) for payload in payloads]
    availability = phase1.Availability("htdemucs", None, None, None)
    first = phase1.render(summaries, availability)
    second = phase1.render(summaries, availability)
    assert first == second
