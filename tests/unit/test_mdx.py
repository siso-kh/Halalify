"""T3 step 3.4: the MDX bag wrapper's torch-free surface (the model itself is a slow test)."""

from __future__ import annotations

from pathlib import Path

import pytest

from voiceiso.models.base import SeparatorError
from voiceiso.models.mdx import BASE_URL, WEIGHTS, MdxExtraSeparator, mdx_extra_spec


def test_the_bag_is_four_files_with_hashes_and_sizes() -> None:
    assert len(WEIGHTS) == 4
    names = {name for name, _, _ in WEIGHTS}
    assert len(names) == 4, "each member is its own checkpoint"
    for name, sha, size in WEIGHTS:
        assert name.endswith(".th")
        assert len(sha) == 64 and " " not in sha
        assert size > 100_000_000


def test_a_missing_member_names_the_file_and_where_to_fetch_it(tmp_path: Path) -> None:
    with pytest.raises(SeparatorError) as caught:
        MdxExtraSeparator(tmp_path)
    message = str(caught.value)
    assert "4 checkpoints" in message
    assert WEIGHTS[0][0] in message
    assert BASE_URL + WEIGHTS[0][0] in message


def test_a_partial_bag_is_refused_rather_than_run(tmp_path: Path) -> None:
    """Three of four members is a different model, not a smaller one."""
    for name, _, _ in WEIGHTS[:3]:
        (tmp_path / name).write_bytes(b"fake")
    with pytest.raises(SeparatorError, match=WEIGHTS[3][0]):
        MdxExtraSeparator(tmp_path)


def test_spec_records_the_bag_and_its_chunking() -> None:
    spec = mdx_extra_spec()
    assert spec.id == "mdx-extra:4.0.1"
    assert spec.sample_rate is None
    assert spec.extra["members"] == "4"
    assert spec.extra["segment_s"] == "7.8"
    assert spec.extra["weights"].count(".th") == 4
    assert "D-027" in spec.note
