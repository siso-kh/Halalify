"""Separation engines behind one chunk-to-chunk contract (T3).

`base` is the contract, `dsp` is the always-available baseline, and `registry` is the single list
of candidates with their weights, hashes and licence verdicts (D-002).
"""

from .base import (
    PRODUCT_SAMPLE_RATE,
    Separator,
    SeparatorError,
    SeparatorSpec,
    run_stream,
    separate_chunk,
)
from .dsp import DspBaseline, DspConfig
from .htdemucs import HtdemucsSeparator
from .mdx import MdxExtraSeparator
from .registry import (
    ENTRIES,
    License,
    ModelEntry,
    ModelUnavailable,
    UnknownModel,
    available,
    describe,
    entries,
    get,
    load,
    models_dir,
)

__all__ = [
    "ENTRIES",
    "PRODUCT_SAMPLE_RATE",
    "DspBaseline",
    "DspConfig",
    "HtdemucsSeparator",
    "License",
    "MdxExtraSeparator",
    "ModelEntry",
    "ModelUnavailable",
    "Separator",
    "SeparatorError",
    "SeparatorSpec",
    "UnknownModel",
    "available",
    "describe",
    "entries",
    "get",
    "load",
    "models_dir",
    "run_stream",
    "separate_chunk",
]
