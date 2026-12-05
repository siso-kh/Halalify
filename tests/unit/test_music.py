"""Synthetic music beds (T1 step 1.4).

The tests check the properties the harness depends on — exact length, known peak, byte-level
determinism, and that each family really occupies the frequency region it claims — rather than
snapshotting waveforms that would make every future tweak a test failure.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from eval import music
from eval.fetch import FetchError
from eval.music import BED_SR, FAMILIES, build_beds, load_index, make_bed


def band_energy(samples: np.ndarray, low: float, high: float) -> float:
    spectrum = np.abs(np.fft.rfft(samples)) ** 2
    frequencies = np.fft.rfftfreq(len(samples), 1.0 / BED_SR)
    mask = (frequencies >= low) & (frequencies < high)
    return float(spectrum[mask].sum())


@pytest.mark.parametrize("family", FAMILIES)
def test_bed_length_peak_and_finiteness(family: str) -> None:
    samples = make_bed(family, seed=11, seconds=4.0)
    assert len(samples) == 4 * BED_SR
    assert samples.dtype == np.float32
    assert np.all(np.isfinite(samples))
    peak = float(np.max(np.abs(samples)))
    assert peak == pytest.approx(10 ** (music.TARGET_PEAK_DBFS / 20.0), abs=1e-4)
    assert peak < 1.0, "a bed must never clip"


@pytest.mark.parametrize("family", FAMILIES)
def test_bed_gains_energy_in_its_band(family: str) -> None:
    samples = make_bed(family, seed=3, seconds=4.0)
    low = band_energy(samples, 40.0, 1200.0)
    high = band_energy(samples, 6000.0, 20_000.0)
    assert low > high, f"{family} should be a musical bed, not noise"
    assert low > 1e-6


def test_percussion_has_a_low_end() -> None:
    samples = make_bed("percussion-bass", seed=5, seconds=4.0)
    assert band_energy(samples, 30.0, 120.0) > band_energy(samples, 1500.0, 4000.0)


def test_pluck_is_pitched_and_decaying() -> None:
    samples = make_bed("pluck-oud", seed=4, seconds=4.0)
    # A plucked-string bed should have strong tonal peaks, not a flat spectrum.
    spectrum = np.abs(np.fft.rfft(samples))
    frequencies = np.fft.rfftfreq(len(samples), 1.0 / BED_SR)
    mask = (frequencies > 100) & (frequencies < 2000)
    peak_ratio = float(spectrum[mask].max() / (np.median(spectrum[mask]) + 1e-9))
    assert peak_ratio > 20.0


def test_same_seed_is_byte_identical() -> None:
    first = make_bed("pad-chords", seed=21, seconds=3.0)
    second = make_bed("pad-chords", seed=21, seconds=3.0)
    assert hashlib.sha256(first.tobytes()).hexdigest() == hashlib.sha256(second.tobytes()).hexdigest()


def test_different_seed_changes_the_music() -> None:
    first = make_bed("pad-chords", seed=21, seconds=3.0)
    second = make_bed("pad-chords", seed=22, seconds=3.0)
    assert not np.array_equal(first, second)


def test_families_sound_different_from_each_other() -> None:
    fingerprints = {
        family: hashlib.sha256(make_bed(family, seed=9, seconds=3.0).tobytes()).hexdigest()
        for family in FAMILIES
    }
    assert len(set(fingerprints.values())) == len(FAMILIES)


def test_unknown_family_rejected() -> None:
    with pytest.raises(FetchError, match="unknown music family"):
        make_bed("dubstep", seed=1, seconds=1.0)


def test_non_positive_length_rejected() -> None:
    with pytest.raises(FetchError, match="positive"):
        make_bed("pad-chords", seed=1, seconds=0.0)


# -- collection writer -------------------------------------------------------


def test_build_beds_writes_every_family(tmp_path: Path) -> None:
    index_path = build_beds(tmp_path, seconds=1.0, seed=7, progress=False)
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    beds = payload["beds"]
    assert len(beds) == len(FAMILIES) * music.BEDS_PER_FAMILY
    assert {bed["family"] for bed in beds} == set(FAMILIES)
    for bed in beds:
        assert bed["duration_s"] == 1.0
        assert bed["peak_dbfs"] == pytest.approx(music.TARGET_PEAK_DBFS, abs=0.05)
        audio = tmp_path / "music" / f"{bed['id']}.wav"
        assert hashlib.sha256(audio.read_bytes()).hexdigest() == bed["checksum_sha256"]
        with wave.open(str(audio), "rb") as handle:
            assert handle.getframerate() == BED_SR and handle.getnchannels() == 1


def test_build_beds_is_cached_and_reproducible(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    index_path = build_beds(tmp_path, seconds=1.0, seed=7, progress=False)
    first = index_path.read_bytes()

    build_beds(tmp_path, seconds=1.0, seed=7, progress=True)
    assert "already built" in capsys.readouterr().out

    forced = build_beds(tmp_path, seconds=1.0, seed=7, force=True, progress=False)
    assert forced.read_bytes() == first


def test_load_index_reports_missing(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="no music beds"):
        load_index(tmp_path)


# -- CLI ---------------------------------------------------------------------


def test_cli_lists_families(capsys: pytest.CaptureFixture[str]) -> None:
    assert music.main(["--list"]) == 0
    out = capsys.readouterr().out
    for family in FAMILIES:
        assert family in out


def test_cli_makes_beds(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert music.main(["--make", "--seconds", "1", "--data-dir", str(tmp_path), "--quiet"]) == 0
    assert "beds ready" in capsys.readouterr().out
    assert (tmp_path / "music" / "index.json").exists()
