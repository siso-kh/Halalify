"""T3 step 3.4: the MDX bag end-to-end on real weights (slow, skipped without them).

    pytest -m slow tests/slow/test_mdx.py
"""

from __future__ import annotations

import numpy as np
import pytest

from voiceiso.models.base import PRODUCT_SAMPLE_RATE, run_stream

pytestmark = pytest.mark.slow


def _mix(seconds: float) -> np.ndarray:
    n = int(round(seconds * PRODUCT_SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / PRODUCT_SAMPLE_RATE
    syllables = 0.5 + 0.5 * np.sin(2 * np.pi * 3.1 * t) ** 2
    harmonics = sum(
        np.sin(2 * np.pi * freq * t) / index for index, freq in enumerate((180, 360, 900, 2400), 1)
    )
    bed = 0.12 * (np.sin(2 * np.pi * 110 * t) + 0.6 * np.sin(2 * np.pi * 220 * t))
    return (0.22 * syllables * harmonics + bed).astype(np.float32)


@pytest.fixture(scope="module")
def separator():
    pytest.importorskip("torch")
    from voiceiso.models.registry import ModelUnavailable, load

    try:
        return load("mdx-extra")
    except ModelUnavailable as exc:
        pytest.skip(str(exc))


def test_every_member_matches_its_recorded_hash(separator) -> None:
    from voiceiso.models.registry import get, verify_weights

    assert verify_weights(get("mdx-extra"))


def test_a_ten_second_clip_is_separated_end_to_end(separator) -> None:
    audio = _mix(10.0)
    output = run_stream(separator, audio, PRODUCT_SAMPLE_RATE, chunk_ms=7_800)
    assert output.shape == audio.shape
    assert output.dtype == np.float32
    assert np.all(np.isfinite(output))
    assert float(np.sqrt(np.mean(output**2))) > 1e-4
