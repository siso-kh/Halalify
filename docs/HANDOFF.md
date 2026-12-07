# Handoff — Phase 1, end of T3

**Written:** 2026-12-06 · **Branch:** `feat/T3-model-benchmark` · **Step reached:** T3 complete except
the sign-off on D-028 and the merge into `dev`.

This file exists so a new chat can pick the work up without re-reading the whole history. Everything
below is in the repository; nothing lives only in a conversation.

## Where the project is

| Stage | Branch | State |
| --- | --- | --- |
| T0 scaffolding | `feat/T0-scaffolding` | merged into `dev`, kept |
| T1 eval dataset | `feat/T1-eval-dataset` | merged into `dev` (`3a64ee5`), kept |
| T2 eval harness | `feat/T2-eval-harness` | merged into `dev`, kept |
| **T3 model benchmark** | `feat/T3-model-benchmark` | **done, on the branch, not yet merged** |
| T4 reference pipeline | — | not started |
| T5 model optimisation | — | not started |
| T6 Android app | — | not started |
| T7 hardening | — | not started |

`main` has not moved since T0; `dev` is the integration branch.

## What T3 produced

1. **Separator contract + registry** (`voiceiso/models/base.py`, `registry.py`): one protocol, a
   registry row per candidate with builder, weights URL/sha256/size (several files allowed via
   `weights_extra`), parameter count and a licence verdict.
2. **C0 DSP baseline** (`dsp.py`): spectral gate, the only redistributable candidate. It removes
   **0.23 dB** on our music-only clips — it is a calibration control, not a product.
3. **C1 htdemucs** (`htdemucs.py`): the quality reference, 84 MB, RTF 0.55.
4. **C4 MDX-Net bag `mdx_extra`** (`mdx.py`): four checkpoints, 670 MB, RTF 0.69.
5. **Licence audit** (`docs/reports/model-licenses.md`): both neural candidates are
   **research-only**; the DSP baseline is the only distributable artefact. D-002 is still open.
6. **Benchmark** (`eval/model_benchmark.py` → `docs/reports/benchmark.md`): subset for all three
   candidates, full set (50 clips) for the winner.
7. **D-028** in `DECISIONS.md`: **proposed**, not accepted.

### The numbers to remember

Subset (12 clips, D-027 chunking, faster-whisper `small`):

| candidate | chunk | WER Δ en | WER Δ ar | music removed | speech dropouts | RTF | weights |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `dsp-baseline` | 480 ms | −0.33 | +0.43 | +0.23 dB | 0 | 0.011 | 0 MB |
| `htdemucs` | 7800 ms | −0.21 | −11.61 | +60.27 dB | 30 | 0.547 | 84 MB |
| `mdx-extra` | 7800 ms | −0.72 | −13.00 | +52.03 dB | 17 | 0.687 | 670 MB |

Full set, winner only: `mdx-extra` WER Δ −4.04 (en) / −6.89 (ar), +42.55 dB removed, 219 speech
dropouts, RTF 0.854. Conversation clips got **worse** (+3.32 pt) — expected for two speakers in one
channel (D-026).

## The next chat's first three jobs, in order

1. **Get D-028 signed off (T3.7).** It proposes two tracks: `mdx-extra` as the quality reference,
   `htdemucs` as what T4/T5 build against, neither shippable. Ask the user; if they say yes, change
   its `Status:` line to `accepted (date)` — do not treat it as accepted before that.
2. **Merge T3 into `dev`** with `git merge --no-ff feat/T3-model-benchmark`, keeping the branch.
   Before the merge, update `README.md`: it has a "What each stage added" table with T0–T2 rows and
   per-stage sections; T3 needs a row and a section (three candidates, what the benchmark measured,
   the licence verdict, the link to `docs/reports/benchmark.md`). Push `dev` with `cloud_git`.
3. **Start T4** from `docs/tasks/T4-reference-pipeline.md`: the `voiceiso run` command behind the
   same separator contract, re-measuring the chosen model at the **production 480 ms chunk** (D-027
   says the benchmark numbers do not transfer). Create `feat/T4-reference-pipeline` from `dev`.

## Setting up a fresh workspace

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"                 # numpy, pytest, jiwer
.venv/bin/pip install -e ".[eval,eval-wer]"       # dataset tooling + faster-whisper for WER
.venv/bin/pip install -e ".[separators]"          # torch, torchaudio, demucs (neural candidates)
```

`ffmpeg` is needed for dataset work: `./scripts/setup_ffmpeg.sh` if it is not on PATH.

Large things are **gitignored and may be absent after a workspace restore**:

* `eval/data/` (~1 GB) — rebuild with `python -m eval.make_dataset` (network, slow).
* `eval/models/` (ASR weights, ~464 MB) — downloaded on first whisper run.
* `models/` (~719 MB) — separator weights. Re-fetch with:

```bash
.venv/bin/python - <<'EOF'
from voiceiso.models.registry import entries
for entry in entries():
    for url, sha, size in entry.weights_files():
        print(url, sha, size)
EOF
```

C1 is one file (`955717e8-8726e21a.th`, 84 141 911 B); C4 is four files in
`https://dl.fbaipublicfiles.com/demucs/mdx_final/`. Verify with
`.venv/bin/python -c "from voiceiso.models.registry import get, verify_weights; print(verify_weights(get('mdx-extra')))"`.

`eval/results/` (gitignored, ~50 MB) holds the per-clip JSON behind every report; if it survives,
`python -m eval.model_benchmark --report-only` re-renders `docs/reports/benchmark.md` in seconds
without re-running a model.

## Commands that matter

```bash
.venv/bin/pytest                       # fast suite: 356 passed, 1 skipped, 7 deselected
.venv/bin/pytest -m slow tests/slow    # real model weights
python -m eval.model_benchmark          # subset, all candidates  (~15 min)
python -m eval.model_benchmark --candidates mdx-extra --full   # + all 50 clips (~45 min)
python -m eval.model_benchmark --report-only
```

## Gotchas that cost time last session

* **Shell commands are capped at 5 minutes.** Long runs must be detached:
  `nohup .venv/bin/python -m eval.model_benchmark ... > .logs/x.log 2>&1 &` then poll the log.
* **Push only through `cloud_git`** (a plain `git push` in the shell silently fails). Commits need
  `GIT_AUTHOR_*` / `GIT_COMMITTER_*` set to the user's name and email.
* **Reports are generated**: `docs/reports/benchmark.md`, `asr-backends.md`, `dataset.md` and
  `hard-clips-diagnosis.md` must be re-rendered by their tools, never hand-edited. `model-licenses.md`
  is the exception (it is prose) and a test checks it against the registry.
* **Slow tests are excluded by default** (`addopts = "-q -m 'not slow'"`).
* **No listening test has ever been done.** Every "quality" claim so far is WER delta + level +
  frame statistics; a dropout count is a level hole, not proof of an audible cut.
* The DSP baseline had a chunk-edge amplification bug found by the benchmark and fixed in `dsp.py`;
  if numbers are compared with anything older than the T3 branch, they are stale.
