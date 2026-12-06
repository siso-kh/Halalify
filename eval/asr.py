"""Word error rate and the Whisper transcription that feeds it (T2 step 2.3; D-025).

WER is the only metric that speaks to priority 1 — speech clarity. It is measured on the clip's
whole timeline, input and output, and reported as a *delta*: how many points worse the output is
than the input it came from. A separator that removes music but costs words shows up as a positive
delta, and nothing else in the harness would catch it.

Two decisions keep the number honest:

* **The edit distance is computed here, over the tokens `eval.normalize_text` produces.** The
  reference and the hypothesis therefore go through the *same* normalisation, and a change to that
  rule set is a visible, versioned change rather than a library's internal default drifting.
* **Transcription settings are fixed** (greedy-free beam of 5, temperature 0, no context
  carry-over between segments), because WER differences between runs must come from the audio and
  not from sampling.

The model is a development-time dependency only (D-025). Nothing in `voiceiso/` imports this
module, and the Android app never sees it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .normalize_text import tokens
from .speech_bank import resample_mono

#: D-025: the smallest Whisper size that is usable in both English and Arabic.
DEFAULT_MODEL = "small"
DEFAULT_COMPUTE_TYPE = "int8"
#: Weights are fetched once and kept out of git; a run records the id, never the file.
MODEL_DIR = Path("eval/models")
ASR_SAMPLE_RATE = 16_000
BEAM_SIZE = 5
CACHE_ENV = "VOICEISO_ASR_CACHE"


class AsrError(Exception):
    """Transcription could not run: missing package, missing weights, or empty audio."""


@dataclass(frozen=True)
class WordErrors:
    """One WER computation, with the edit operations that produced it."""

    rate: float
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int

    @property
    def correct(self) -> int:
        return self.reference_words - self.substitutions - self.deletions


def _edit_operations(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) of the cheapest alignment of two token lists.

    Plain Levenshtein with a backtrace, because S/D/I are reported separately: "it dropped a third
    of the words" and "it replaced a third of the words" are different failures to diagnose.
    """
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = [[0] * columns for _ in range(rows)]
    for row in range(rows):
        cost[row][0] = row
    for column in range(columns):
        cost[0][column] = column
    for row in range(1, rows):
        reference_token = reference[row - 1]
        for column in range(1, columns):
            substitute = cost[row - 1][column - 1] + (reference_token != hypothesis[column - 1])
            delete = cost[row - 1][column] + 1
            insert = cost[row][column - 1] + 1
            cost[row][column] = min(substitute, delete, insert)

    substitutions = deletions = insertions = 0
    row, column = len(reference), len(hypothesis)
    while row > 0 or column > 0:
        if row > 0 and column > 0 and cost[row][column] == cost[row - 1][column - 1] + (
            reference[row - 1] != hypothesis[column - 1]
        ):
            if reference[row - 1] != hypothesis[column - 1]:
                substitutions += 1
            row, column = row - 1, column - 1
        elif row > 0 and cost[row][column] == cost[row - 1][column] + 1:
            deletions += 1
            row -= 1
        else:
            insertions += 1
            column -= 1
    return substitutions, deletions, insertions


def word_error_rate(reference: str, hypothesis: str) -> WordErrors:
    """WER of `hypothesis` against `reference`, both normalised by `normalize_text`.

    An empty reference cannot be scored (every word would be an insertion), so it is an error
    rather than a zero: a clip without a transcript belongs in the "not measured" column.
    """
    reference_tokens = tokens(reference)
    if not reference_tokens:
        raise ValueError("reference transcript is empty after normalisation; WER is undefined")
    hypothesis_tokens = tokens(hypothesis)
    substitutions, deletions, insertions = _edit_operations(reference_tokens, hypothesis_tokens)
    errors = substitutions + deletions + insertions
    return WordErrors(
        rate=errors / len(reference_tokens),
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_words=len(reference_tokens),
    )


def wer_delta_points(reference: str, input_text: str, output_text: str) -> dict[str, float]:
    """The work statement's number: WER(output) − WER(input), in points, both against reference."""
    before = word_error_rate(reference, input_text)
    after = word_error_rate(reference, output_text)
    return {
        "wer_input": round(before.rate, 4),
        "wer_output": round(after.rate, 4),
        "wer_delta_points": round((after.rate - before.rate) * 100.0, 2),
        "wer_reference_words": before.reference_words,
    }


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str | None
    duration_s: float


class Transcriber:
    """A cached Whisper model, wrapped so the harness only ever asks for `transcribe`.

    Loading is lazy: a run without `--wer` never imports the runtime, and the import stays out of
    the test suite's critical path. The model id is recorded in every run config so a number can
    always be traced back to the exact weights that produced it.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        device: str = "cpu",
        download_root: Path | str = MODEL_DIR,
        local_files_only: bool = False,
    ) -> None:
        self.model = model
        self.compute_type = compute_type
        self.device = device
        self.download_root = Path(download_root)
        self.local_files_only = local_files_only
        self._engine = None

    @property
    def id(self) -> str:
        """Stable name for a run config, e.g. `faster-whisper:small:int8`."""
        return f"faster-whisper:{self.model}:{self.compute_type}"

    def _load(self):
        if self._engine is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise AsrError(
                    "faster-whisper is not installed; `.venv/bin/pip install faster-whisper` (D-025)"
                ) from exc
            self.download_root.mkdir(parents=True, exist_ok=True)
            self._engine = WhisperModel(
                self.model,
                device=self.device,
                compute_type=self.compute_type,
                download_root=str(self.download_root),
                local_files_only=self.local_files_only,
            )
        return self._engine

    def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
    ) -> Transcript:
        """Transcribe mono float32 audio of any length, resampling to Whisper's 16 kHz first."""
        audio = np.asarray(samples, dtype=np.float32)
        if audio.size == 0:
            return Transcript(text="", language=language, duration_s=0.0)
        if sample_rate != ASR_SAMPLE_RATE:
            audio = resample_mono(audio, sample_rate, ASR_SAMPLE_RATE)
        segments, info = self._load().transcribe(
            audio,
            language=language,
            beam_size=BEAM_SIZE,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return Transcript(
            text=text,
            language=getattr(info, "language", language),
            duration_s=round(len(audio) / ASR_SAMPLE_RATE, 3),
        )
