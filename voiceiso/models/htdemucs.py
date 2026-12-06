"""C1 — Demucs v4 `htdemucs`, vocals stem: the quality reference (T3 step 3.3).

Demucs separates a mix into four stems (drums, bass, other, vocals). Only the vocals stem matters
here: the product keeps voice and discards the bed, so the other three are computed and thrown
away. That is wasteful, and it is deliberate — this candidate exists to answer "how good can a
desktop-class model be on our set?", not "how cheaply can we run?". The cheap path is a separate
step (T5), where the same graph is exported and pruned.

**Chunking is a quality decision, not a plumbing detail.** htdemucs was trained on 7.8 s segments
and its transformer attends across the whole segment. Handing it 480 ms of audio (the product's
chunk, `base.DEFAULT_CHUNK_MS`) is out of distribution: the model sees a fragment, no context, and
the estimate is visibly worse. So this wrapper keeps the contract (`chunk in → same chunk out`,
stateful-safe) and lets the *caller* choose the chunk, while the registry records that the
benchmark must run it at its native segment (`segment_s`, 7.8 s), not at 480 ms. D-027 records that
choice and why the numbers are not comparable across chunk sizes.

**Rate.** The model runs at 44.1 kHz while the product and the eval set are 48 kHz (D-012). The
wrapper resamples the chunk to the model rate and back with torchaudio's sinc resampler, then
forces the output to the input length, so a chunk boundary never shifts the timeline.

**Weights.** The released `955717e8-8726e21a.th` package is read directly (`klass` + `kwargs` +
`state`), never through Demucs' downloader: the registry holds the URL and the hash, and a build
either finds the file or fails loudly. Nothing here downloads at run time.

Torch, torchaudio and demucs are imported inside the methods: the registry, the harness and every
other model stay importable on a machine that has no torch, and a missing torch is reported as a
`SeparatorError` naming the install command rather than an `ImportError` from three frames down.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import SeparatorError, SeparatorSpec

#: The released checkpoint and where it comes from. The registry reads these, so a download and a
#: hash can never drift apart from the wrapper that needs them.
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th"
WEIGHTS_FILENAME = Path(WEIGHTS_URL).name

#: htdemucs was trained on 39/5 s segments; that is the chunk the benchmark uses (D-027).
DEFAULT_SEGMENT_S = 7.8
#: The stem the product wants. The other three are computed and discarded.
VOCALS_SOURCE = "vocals"


def torch_stack():
    """Import the neural stack, or explain the one command that installs it."""
    try:
        import torch
        import torchaudio
        from demucs.apply import apply_model
    except ImportError as exc:
        raise SeparatorError(
            "htdemucs needs torch, torchaudio and demucs: "
            "pip install -e '.[separators]' (CPU wheels: "
            "pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu)"
        ) from exc
    return torch, torchaudio, apply_model


def htdemucs_spec(
    *,
    model_rate: int = 44_100,
    segment_s: float = DEFAULT_SEGMENT_S,
    overlap: float = 0.25,
    device: str = "cpu",
) -> SeparatorSpec:
    """The identity a benchmark row and a run config can quote."""
    return SeparatorSpec(
        name="htdemucs",
        version="4.0.1",
        sample_rate=None,  # any rate is accepted; the wrapper resamples to `model_rate`
        latency_ms=0.0,  # block model: no delay beyond the chunk it is handed
        note=(
            "Demucs v4 htdemucs vocals stem; mono is fed to the stereo model on both channels; "
            "research-only weights (D-002); benchmark at segment_s, not at the product chunk (D-027)"
        ),
        extra={
            "weights": WEIGHTS_FILENAME,
            "model_rate": str(model_rate),
            "segment_s": f"{segment_s:g}",
            "overlap": f"{overlap:g}",
            "device": str(device),
            "vocals_source": VOCALS_SOURCE,
        },
    )


def resampled_length(samples: int, source_rate: int, target_rate: int) -> int:
    """How many samples `samples` become at another rate (never zero)."""
    if source_rate == target_rate:
        return samples
    return max(1, int(round(samples * target_rate / source_rate)))


def fit_length(samples: np.ndarray, length: int) -> np.ndarray:
    """Pad or trim to `length`, so a chunk boundary never shifts the timeline."""
    if samples.size == length:
        return samples
    if samples.size > length:
        return samples[:length]
    return np.pad(samples, (0, length - samples.size))


def vocals_from_model(
    model,
    audio: np.ndarray,
    sample_rate: int,
    *,
    model_rate: int,
    segment_s: float,
    overlap: float,
    device: str,
    vocals_index: int,
) -> np.ndarray:
    """The one inference path shared by every Demucs wrapper (C1 and C4, step 3.4).

    Resample to the model rate, run the model on a stereo copy of the mono chunk, keep the vocals
    stem, average its channels back to mono, resample to the input rate and fit the length. Kept in
    one place so the two candidates cannot drift apart in what they measure.
    """
    torch, torchaudio, apply_model = torch_stack()
    mono = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)  # (1, n)
    if sample_rate != model_rate:
        mono = torchaudio.functional.resample(mono, sample_rate, model_rate)
    # The models are stereo and were trained on stereo; mono goes to both channels.
    mix = mono.repeat(2, 1).unsqueeze(0)  # (1, channels, n)
    with torch.inference_mode():
        stems = apply_model(
            model,
            mix,
            device=device,
            shifts=0,  # no shift augmentation: deterministic, and twice as fast
            split=True,
            overlap=overlap,
            segment=segment_s,
            progress=False,
        )
    # (batch, sources, channels, n) -> the vocals stem, both channels averaged back to mono
    vocals = stems[0, vocals_index].float().mean(dim=0).unsqueeze(0)  # (1, n)
    if sample_rate != model_rate:
        vocals = torchaudio.functional.resample(vocals, model_rate, sample_rate)
    result = fit_length(vocals.squeeze(0).numpy().astype(np.float32, copy=False), audio.size)
    return np.ascontiguousarray(result, dtype=np.float32)


class HtdemucsSeparator:
    """Runs htdemucs on each chunk and returns its vocals stem, resampled back to the input rate."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        segment_s: float = DEFAULT_SEGMENT_S,
        overlap: float = 0.25,
        device: str = "cpu",
        threads: int | None = None,
    ) -> None:
        if segment_s <= 0.0:
            raise ValueError(f"segment_s must be positive, got {segment_s}")
        if not 0.0 <= overlap < 1.0:
            raise ValueError(f"overlap must be in [0, 1), got {overlap}")
        if weights_path is None:
            # Deferred: registry imports this module, so importing it back at module level cycles.
            from .registry import models_dir

            weights_path = models_dir() / WEIGHTS_FILENAME
        self.weights_path = Path(weights_path)
        self.segment_s = float(segment_s)
        self.overlap = float(overlap)
        self.device = str(device)
        self.threads = threads
        self._torch = self._torchaudio = self._apply_model = None
        self._model = None
        self._vocals_index: int | None = None
        self.model_rate = 44_100
        self._load()
        self.spec = htdemucs_spec(
            model_rate=self.model_rate,
            segment_s=self.segment_s,
            overlap=self.overlap,
            device=self.device,
        )

    # -- construction --------------------------------------------------------

    def _load(self) -> None:
        if not self.weights_path.is_file():
            raise SeparatorError(
                f"htdemucs weights missing at {self.weights_path} "
                f"({self.weights_path.stat().st_size if self.weights_path.exists() else 0} bytes); "
                f"fetch {WEIGHTS_URL} into {self.weights_path.parent}"
            )
        torch, torchaudio, apply_model = torch_stack()
        if self.threads is not None:
            torch.set_num_threads(int(self.threads))
        try:
            package = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        except Exception as exc:  # noqa: BLE001 - any unreadable file must be one clear error
            raise SeparatorError(
                f"{self.weights_path} could not be read as a Demucs checkpoint: {exc}"
            ) from exc
        if not isinstance(package, dict) or "klass" not in package or "state" not in package:
            raise SeparatorError(
                f"{self.weights_path} is not a Demucs checkpoint: expected a dict with "
                "'klass' and 'state', got "
                f"{sorted(package) if isinstance(package, dict) else type(package).__name__}"
            )
        model = package["klass"](**package.get("kwargs", {}))
        model.load_state_dict(package["state"])
        model.eval()
        sources = list(model.sources)
        if VOCALS_SOURCE not in sources:
            raise SeparatorError(f"htdemucs has no {VOCALS_SOURCE!r} stem, only {sources}")
        self._model = model
        self._vocals_index = sources.index(VOCALS_SOURCE)
        self.model_rate = int(model.samplerate)
        self._torch, self._torchaudio, self._apply_model = torch, torchaudio, apply_model

    # -- contract ------------------------------------------------------------

    def reset(self) -> None:
        """Nothing to clear: each chunk is separated on its own (no history between chunks)."""

    def separate(self, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = np.asarray(chunk, dtype=np.float32)
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)
        return vocals_from_model(
            self._model,
            audio,
            sample_rate,
            model_rate=self.model_rate,
            segment_s=self.segment_s,
            overlap=self.overlap,
            device=self.device,
            vocals_index=self._vocals_index,
        )
