"""T3 step 3.3: the htdemucs wrapper's torch-free contract and its failure messages.

The model itself needs weights and torch, so it is exercised in `tests/slow/test_demucs.py`. What
can be checked on any machine is what a caller sees when the stack is missing, plus the resampling
arithmetic that keeps a chunk's length sample-exact across the 44.1 kHz model and 48 kHz product.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from voiceiso.models.base import SeparatorError
from voiceiso.models.htdemucs import (
    DEFAULT_SEGMENT_S,
    WEIGHTS_FILENAME,
    WEIGHTS_URL,
    fit_length,
    htdemucs_spec,
    resampled_length,
)


def test_missing_weights_name_the_file_and_the_url(tmp_path: Path) -> None:
    from voiceiso.models.htdemucs import HtdemucsSeparator

    missing = tmp_path / WEIGHTS_FILENAME
    with pytest.raises(SeparatorError) as caught:
        HtdemucsSeparator(missing)
    message = str(caught.value)
    assert str(missing) in message
    assert WEIGHTS_URL in message


def test_a_file_that_is_not_a_checkpoint_is_refused_by_name(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from voiceiso.models.htdemucs import HtdemucsSeparator

    bogus = tmp_path / WEIGHTS_FILENAME
    bogus.write_bytes(b"not a checkpoint")
    with pytest.raises(SeparatorError, match="could not be read"):
        HtdemucsSeparator(bogus)


def test_resampled_length_rounds_and_never_reaches_zero() -> None:
    assert resampled_length(48_000, 48_000, 48_000) == 48_000
    assert resampled_length(48_000, 48_000, 44_100) == 44_100
    assert resampled_length(1, 48_000, 44_100) == 1
    assert resampled_length(0, 48_000, 44_100) == 1  # kept non-empty so a rate change is total


def test_fit_length_pads_trims_and_leaves_an_exact_match_alone() -> None:
    samples = np.arange(10, dtype=np.float32)
    assert fit_length(samples, 10) is samples
    np.testing.assert_array_equal(fit_length(samples, 6), samples[:6])
    padded = fit_length(samples, 13)
    np.testing.assert_array_equal(padded[:10], samples)
    np.testing.assert_array_equal(padded[10:], np.zeros(3, dtype=np.float32))


def test_spec_records_the_chunking_decision() -> None:
    spec = htdemucs_spec(model_rate=44_100, segment_s=DEFAULT_SEGMENT_S)
    assert spec.id == "htdemucs:4.0.1"
    assert spec.sample_rate is None, "the wrapper resamples, so it accepts the product rate"
    assert spec.extra["segment_s"] == "7.8"
    assert spec.extra["weights"] == WEIGHTS_FILENAME
    assert spec.extra["model_rate"] == "44100"
    assert "D-027" in spec.note
