# T3 — Model benchmark and selection

**Branch:** `feat/T3-model-benchmark` · **Depends on:** T2 · **Gate:** ranked report + written justification

Acceptance: ranked comparison of ≥ 3 candidates with quality, speed, size, license; recommended model.

## Plan (recorded before code)

**What T3 leans on.** `eval.harness` (T2) scores anything shaped like `run(samples, sr) → samples`
and records WER delta, attenuation, dropouts, artifacts and RTF per clip, with the run's config
attached. T3 therefore adds no metric code: it adds *separators* and the plumbing that lets the
harness call them, then compares the numbers.

**Two interfaces, deliberately separate.**

| Layer | File | Shape | Why |
| --- | --- | --- | --- |
| engine contract | `voiceiso/models/base.py` | `Separator.separate(chunk, sample_rate) -> chunk` | the product will be chunked and streaming (T4), so the model API is per-chunk from day one |
| harness adapter | `eval/model_pipeline.py` | `Pipeline.run(samples, sr)` wrapping a `Separator` | keeps `eval/` free of torch: the harness never imports a model family it is not running |

**Registry, one row per candidate** (`voiceiso/models/registry.py`): name, loader, weights URL,
weights sha256, size, parameter count, licence quote + URL + date + verdict
(`redistributable` / `research-only` / `unknown`). A candidate whose weights cannot be fetched or
loaded is *skipped with a recorded reason*, never silently dropped from the report.

**Weights** live in `models/` (gitignored, hashes in the registry, `VOICEISO_MODELS_DIR`
override). Nothing is downloaded at run time by the product; this is a build-time step.

**Benchmark protocol on this host** (2 vCPU, 4 GB, no GPU, 18 GB free, 5-minute shell cap):

* everyone runs the **same 12-clip stratified subset**: `lec-en-01`, `lec-ar-01`, `news-en-01`,
  `inst-ar-01`, `conv-en-01`, `phone-en-01`, `phone-ar-01`, `spch-en-01`, `spch-ar-01`,
  `mus-nn-01`, `mus-nn-02`, `sil-nn-01` — both languages, every category, both controls;
* the **winner then runs the full 50** before it is recommended;
* every report row names the subset it came from (the harness already records `clips_requested`);
* runs are detached to `eval/results/<run-id>/run.log` and polled; per-clip cache makes a killed
  run resumable rather than wasted.

**Expected cost** (measured later, not assumed): C1 htdemucs on 12 clips ≈ 7.7 min of audio at
RTF ~1–2 on 2 cores → 10–20 min; the full set for the winner ≈ 30–60 min. C3 (BS-RoFormer) may not
fit in 4 GB; if it does not, the report says "not runnable here" with the memory error, which is a
finding, not a failure.

**Order of work.** Interface and registry first (3.1), then the two candidates that are certain to
run here (C0, C1), then the optional ones. Licence audit (3.5) happens **before** any full-set run
so the report never depends on a model whose terms were never checked (D-002).

**The ASR question the user asked for.** Step 3.0 compares transcription backends on the subset
and reports which is better in which situation, so the WER column of the benchmark is known not to
be an artifact of one recogniser (D-025 follow-up).

**Effort:** 3.0 ≈ 2 h · 3.1 ≈ 1 h · 3.2 ≈ 2 h · 3.3 ≈ 2 h · 3.4 ≈ 3 h · 3.5 ≈ 1 h · 3.6 ≈ 1 h +
~1 h of detached runs · 3.7 ≈ 1 h.

**What would stop T3:** no candidate is both runnable here and legally distributable. Then the
honest outcome is "desktop quality target reachable only with research-only weights" and the
product decision moves to the user (D-002), not papered over in a report.

## Candidates (in evaluation order)

| # | Candidate | Role | License to verify |
| --- | --- | --- | --- |
| C0 | `dsp-baseline` (no ML: center extraction + spectral gate) | baseline, always available, license-clean | ours |
| C1 | `htdemucs` vocals stem (Demucs v4) | quality reference | code MIT, **weights research-only (D-002)** |
| C2 | `open-unmix` umxhq / umxl vocals | lighter, classical | code MIT, weights CC BY-NC-SA |
| C3 | BS-RoFormer / MelBand-RoFormer vocals checkpoint | best quality class, heaviest | per-checkpoint, must be recorded |
| C4 | MDX-Net ONNX variants (UVR family) | mobile-friendly ONNX path | per-model, usually no explicit grant |
| C5 (optional) | a speech-enhancement model (e.g. DeepFilterNet/FRCRN class) | noise, not music — only if it helps nasheed | verify |

On this 2-core / 4 GB host, expect C1 and C3 to be slow (RTF ≫ 1). If a full-set run is
impractical, the protocol is: identical 12-clip stratified subset for all candidates, full set
for the winner — and the report states which rows used the subset. No metric is ever reported
without saying which set produced it.

## Measurements per candidate
Quality (WER delta, attenuation, speech-preservation), RTF, peak RSS, model file size,
parameter count, license evidence (URL + quote + date), ONNX/TFLite export feasibility.
Also: behavior on the nasheed category specifically, since that is where the product
distinction lives.

## Mini-steps

- [ ] 3.0 **ASR backend comparison** (D-025 follow-up): faster-whisper `small`, whisper.cpp `base`,
      Vosk `en`/`ar` on the 12-clip subset. Report WER per backend per language, RTF on 2 vCPU,
      model size, licence — and state which backend the benchmark's WER column uses.
      check: `docs/reports/asr-backends.md` with a table and a recommendation per language.
- [ ] 3.1 `Separator` interface finalised (`chunk → chunk`, stateful-safe, streaming-friendly)
      plus `models/registry.py` (name → loader, license metadata, weights hash).
      check: `pytest tests/unit/test_registry.py`; unknown model → clear error.
- [ ] 3.2 Implement C0 DSP baseline + tests with known synthetic mixes.
      check: attenuation measured on synthetic mix ≈ designed value; speech-only control ≈ 0 dB gain change.
- [ ] 3.3 Implement C1 wrapper (chunked, memmapped weights, segment size tuned to 4 GB).
      check: 30 s clip processes end-to-end; `tests/slow/test_demucs.py`.
- [ ] 3.4 Add C2/C3/C4 wrappers, one per commit, skipping gracefully if weights cannot load.
      check: each wrapper has a smoke test on a 10 s clip.
- [ ] 3.5 License audit file `docs/reports/model-licenses.md` with exact quotes and links.
      check: every shipped/compared model row has a license verdict: `redistributable`,
      `research-only`, or `unknown` — no blanks.
- [ ] 3.6 Run the benchmark (subset → winner full set), generate `docs/reports/benchmark.md`
      including a recommendation and the trade-off discussion (voice quality first).
      check: numbers traceable to `eval/results/<run-id>/results.json`.
- [ ] 3.7 Decision recorded in `DECISIONS.md` (chosen model, why, what would change the choice),
      then escalate to you for sign-off before T4 pins it.

## Evidence (filled while executing)

```
(nothing yet; each mini-step records its command and output here)
```

## Exits
A chosen model, a documented license verdict, and a measurable reason — or a clear
statement that the desktop targets are not reachable with any candidate tested.
