"""T3 step 3.1: one registry, and every candidate carries a licence verdict."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from voiceiso.models.base import Separator
from voiceiso.models.registry import (
    VERDICTS,
    ModelUnavailable,
    UnknownModel,
    available,
    describe,
    entries,
    get,
    load,
    models_dir,
)


def test_every_candidate_has_a_licence_verdict_with_evidence() -> None:
    assert entries(), "the registry must not be empty"
    for entry in entries():
        assert entry.license.verdict in VERDICTS, entry.id
        assert entry.license.source.strip(), entry.id
        assert entry.license.checked.strip(), entry.id
        assert entry.license.summary.strip(), entry.id


def test_unknown_model_lists_the_known_ones() -> None:
    with pytest.raises(UnknownModel, match="dsp-baseline"):
        get("demucs-mega")


def test_the_baseline_loads_and_is_the_registered_identity() -> None:
    separator = load("dsp-baseline")
    assert isinstance(separator, Separator)
    assert separator.spec.name == "dsp-baseline"
    assert "dsp-baseline" in available()


def test_a_candidate_that_cannot_be_built_explains_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VOICEISO_MODELS_DIR", str(tmp_path))
    assert "htdemucs" not in available()
    with pytest.raises(ModelUnavailable, match="weights missing"):
        load("htdemucs")


def test_a_candidate_is_available_only_when_its_weights_are(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VOICEISO_MODELS_DIR", str(tmp_path))
    assert not get("htdemucs").available
    assert get("htdemucs").blocked_reason() and "weights missing" in get("htdemucs").blocked_reason()
    # A file at the recorded path is enough for `available`; loading it is a separate step.
    path = get("htdemucs").weights_path()
    assert path is not None
    path.write_bytes(b"not really the checkpoint")
    assert get("htdemucs").available
    assert "htdemucs" in available()
    assert get("htdemucs").blocked_reason() is None


def test_describe_is_json_safe_and_records_the_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VOICEISO_MODELS_DIR", str(tmp_path))
    payload = describe("htdemucs")
    assert payload["license"]["verdict"] == "research-only"
    assert payload["available"] is False
    assert payload["weights_present"] is False
    assert payload["unavailable_reason"]
    json.dumps(payload)  # a report writer must be able to serialise it


def test_weights_path_uses_the_override_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VOICEISO_MODELS_DIR", str(tmp_path / "weights"))
    path = get("htdemucs").weights_path()
    assert path is not None
    assert path.parent == tmp_path / "weights"
    assert path.name.endswith(".th")


def test_default_weights_directory_is_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOICEISO_MODELS_DIR", raising=False)
    assert models_dir() == Path("models")


def test_a_builder_that_returns_another_model_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from voiceiso.models import registry

    class Impostor:
        spec = type("S", (), {"name": "something-else", "version": "1", "extra": {}})()

        def separate(self, chunk, sample_rate):  # pragma: no cover - never called
            return chunk

        def reset(self) -> None:  # pragma: no cover
            pass

    original = registry.ENTRIES["dsp-baseline"]
    monkeypatch.setitem(
        registry.ENTRIES,
        "dsp-baseline",
        type(original)(**{**original.__dict__, "builder": Impostor}),
    )
    with pytest.raises(ModelUnavailable, match="not this candidate"):
        load("dsp-baseline")


def test_a_multi_file_candidate_needs_every_one_of_its_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("VOICEISO_MODELS_DIR", str(tmp_path))
    entry = get("mdx-extra")
    files = entry.weights_files()
    paths = entry.weights_paths()
    assert len(files) == 4, "a Demucs bag is four checkpoints"
    assert all(url.startswith("https://") for url, _, _ in files), "extras keep their full URL"
    assert not entry.available
    assert "weights missing" in (entry.blocked_reason() or "")
    # A partial bag must stay unavailable: three of four is a different model.
    for path in paths[:3]:
        path.write_bytes(b"fake")
    assert not entry.available
    assert paths[3].name in (entry.blocked_reason() or "")
    paths[3].write_bytes(b"fake")
    assert entry.available
    payload = describe("mdx-extra")
    assert len(payload["weights_files"]) == 4
    assert all(item["present"] for item in payload["weights_files"])


def test_verify_weights_checks_every_file_not_just_the_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from voiceiso.models.registry import verify_weights

    monkeypatch.setenv("VOICEISO_MODELS_DIR", str(tmp_path))
    entry = get("mdx-extra")
    for path in entry.weights_paths():
        path.write_bytes(b"not the checkpoint")
    with pytest.raises(ModelUnavailable, match="weights hash mismatch"):
        verify_weights(entry)
