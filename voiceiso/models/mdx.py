"""C4 — MDX-Net: the `mdx_extra` bag, the third candidate (T3 step 3.4).

MDX-Net is the other family the music-separation world compares against Demucs: a waveform-in,
spectrogram-mask architecture, released by the same group as a *bag* of four independently trained
models whose outputs are combined. The bag matters for two product reasons:

* it is the closest classical counterpart to C1, so "is htdemucs actually better?" gets an answer
  on our own clips instead of on a paper's numbers;
* each member is a plain, exportable PyTorch graph, which is the path T5 walks towards a phone-sized
  artefact — so its quality-per-megabyte is the number that decides whether that path is worth it.

**Why four weight files.** A bag is four checkpoints, not one. The registry therefore carries a
*list* of weight files for this row (`weights_extra`), each with its own sha256 and size, and treats
the candidate as unavailable unless all four are present and verifiable. A candidate whose bag is
half-downloaded would otherwise produce a plausible-looking number from a different model.

**Chunking.** Same rule as C1 (D-027): the benchmark runs it at the 7.8 s segment the members were
trained on, not at the product's 480 ms chunk, and the run config records that.

**Quantized variant not used.** `mdx_extra_q` is half the size and the obvious mobile candidate, but
it loads only through `diffq`, which has no working build on Python 3.12 here; that is recorded in
`docs/tasks/T3-model-benchmark.md` rather than worked around with a patched loader.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import SeparatorError, SeparatorSpec
from .htdemucs import DEFAULT_SEGMENT_S, fit_length, torch_stack, vocals_from_model

#: Where the four checkpoints live upstream.
BASE_URL = "https://dl.fbaipublicfiles.com/demucs/mdx_final/"

#: filename, sha256, bytes — the bag `mdx_extra` (demucs 4.1's remote/mdx_extra.yaml).
WEIGHTS: tuple[tuple[str, str, int], ...] = (
    (
        "5d2d6c55-db83574e.th",
        "db83574e05b2308f76e2764819da673f2d16d437b9e619f5fcb72f275fc0e24f",
        167_391_595,
    ),
    (
        "a1d90b5c-ae9d2452.th",
        "ae9d245283bf24b552913ee233a1101dcd0aeaed59b1c0a2da0e1f6eda15101b",
        167_391_595,
    ),
    (
        "cfa93e08-61801ae1.th",
        "61801ae1567d606c97a9c3469e943ae306d0a873eeb60d623ae7cfc7042b3f68",
        167_399_275,
    ),
    (
        "e51eebcc-c1b80bdd.th",
        "c1b80bdd6de58274abf359e66822a76f49ce2b9f086fc5dc917ac14598e6bebf",
        167_399_275,
    ),
)


def mdx_extra_spec(
    *,
    model_rate: int = 44_100,
    segment_s: float = DEFAULT_SEGMENT_S,
    overlap: float = 0.25,
    device: str = "cpu",
) -> SeparatorSpec:
    """The identity a benchmark row quotes (one row, four files)."""
    return SeparatorSpec(
        name="mdx-extra",
        version="4.0.1",
        sample_rate=None,  # resampled like C1
        latency_ms=0.0,
        note=(
            "MDX-Net bag of 4 models (demucs `mdx_extra`), vocals stem; mono fed to both channels; "
            "research-only weights (D-002); benchmarked at segment_s (D-027)"
        ),
        extra={
            "weights": ",".join(name for name, _, _ in WEIGHTS),
            "model_rate": str(model_rate),
            "segment_s": f"{segment_s:g}",
            "overlap": f"{overlap:g}",
            "device": str(device),
            "members": str(len(WEIGHTS)),
            "vocals_source": "vocals",
        },
    )


class MdxExtraSeparator:
    """Four MDX-Net checkpoints combined as one bag; returns the bag's vocals stem."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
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
        if weights_dir is None:
            # Deferred: registry imports this module, so importing it back at module level cycles.
            from .registry import models_dir

            weights_dir = models_dir()
        self.weights_dir = Path(weights_dir)
        self.weights_paths = tuple(self.weights_dir / name for name, _, _ in WEIGHTS)
        self.segment_s = float(segment_s)
        self.overlap = float(overlap)
        self.device = str(device)
        self.threads = threads
        self._model = None
        self._vocals_index: int | None = None
        self.model_rate = 44_100
        self._load()
        self.spec = mdx_extra_spec(
            model_rate=self.model_rate,
            segment_s=self.segment_s,
            overlap=self.overlap,
            device=self.device,
        )

    # -- construction --------------------------------------------------------

    def _load(self) -> None:
        missing = [path for path in self.weights_paths if not path.is_file()]
        if missing:
            raise SeparatorError(
                f"mdx-extra needs all {len(WEIGHTS)} checkpoints in {self.weights_dir}; "
                f"missing {missing[0].name} (fetch {BASE_URL}{missing[0].name})"
            )
        torch, _, _ = torch_stack()
        from demucs.apply import BagOfModels
        from demucs.states import load_model

        if self.threads is not None:
            torch.set_num_threads(int(self.threads))
        members = []
        for path in self.weights_paths:
            try:
                package = torch.load(path, map_location="cpu", weights_only=False)
            except Exception as exc:  # noqa: BLE001 - any unreadable file must be one clear error
                raise SeparatorError(
                    f"{path} could not be read as a Demucs checkpoint: {exc}"
                ) from exc
            members.append(load_model(package))
        bag = BagOfModels(models=members, weights=None, segment=self.segment_s)
        bag.eval()
        sources = list(bag.models[0].sources)
        if "vocals" not in sources:
            raise SeparatorError(f"mdx-extra has no 'vocals' stem, only {sources}")
        self._model = bag
        self._vocals_index = sources.index("vocals")
        self.model_rate = int(bag.models[0].samplerate)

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
