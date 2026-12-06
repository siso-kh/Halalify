# T2 — Evaluation harness

**Branch:** `feat/T2-eval-harness` · **Depends on:** T1 · **Gate:** one command → results table + per-clip outputs

Acceptance: one command produces a results table and per-clip outputs.

## Plan (recorded before code)

**What T2 leans on (already in `dev`).** `eval/manifest.json` — 50 clips with checksums,
reference transcripts, mixing recipes and categories; `eval/normalize_text.py` — the single rule
set for WER text; `eval/data/` — rebuilt from empty by `python -m eval.make_dataset`; and the
three controls (`speech-only`, `music-only`, `silence`) that make a wrong metric visible.

**What T2 adds.**

| File | Purpose |
| --- | --- |
| `eval/harness.py` | `python -m eval.harness` — the gate command from `docs/PLAN.md` §4: loads the manifest, runs a `Pipeline`, writes results |
| `eval/metrics.py` | attenuation, speech preservation, RTF, memory, artifact proxies — pure functions, no I/O, each with an analytic unit test |
| `eval/asr.py` | one wrapper around the chosen ASR backend (D-025); model loaded once, returns normalised tokens |
| `eval/results_report.py` | `results.json` → `report.md`: per-category table, run config, git sha, model hashes, honesty fields |
| `eval/ab_export.py` | `ab/<clip>/{input,output,residual,music_ref}.wav` + a seeded `blind_key.json` written separately |

**The `Pipeline` protocol.** `name`, `version`, `run(samples, sample_rate) -> samples`, same
length in and out. T2 ships two implementations: `Passthrough` (identity — the calibration
baseline) and `FakeSeparator` (deterministic, e.g. attenuates a known band by a known dB), so
the metrics can be checked against a result whose true answer is known before any model is
introduced. T3 plugs the real candidates into the same protocol.

**Run identity and resumability.** A run is `eval/results/<run-id>/` where
`<run-id> = <utc-stamp>-<git sha7>-<config hash>`; each clip's result is cached by
`sha256(input audio) + config hash`, so `--resume` continues an interrupted run and re-running
unchanged inputs costs seconds. A full-manifest Whisper pass is ~90 min on 2 vCPU, so runs are
detached to `eval/results/<run-id>/run.log` and polled — never run inside one shell call.

**Honesty rules (non-negotiable, they are the point of the harness).**

* a clip with no reference transcript has `wer: null`, never `0`;
* a metric that could not be computed is `null` with a reason string, and the report lists it;
* every reported row carries the model/backend name and version that produced it;
* the blind key never appears in the A/B filenames (only in `blind_key.json`).

**Estimated effort per mini-step.** 2.1 ≈ 1 h · 2.2 ≈ 1.5 h · 2.3 ≈ 2 h (first model download)
· 2.4 ≈ 1 h · 2.5 ≈ 0.5 h · 2.6 ≈ 1 h plus a ~90 min detached run.

**Blocking question:** the WER backend. Options, cost and recommendation are in
`DECISIONS.md` **D-025** (proposed) — mini-step 2.3 does not start until that is answered.

## Metrics, with exact definitions

| Metric | Implementation | Sanity check |
| --- | --- | --- |
| WER | `faster-whisper` (int8, CPU; `small` for EN, multilingual `small` for AR), normalized text, `jiwer`-style edit distance | passthrough baseline → delta 0.00 |
| WER delta | `WER(output) − WER(input)`, absolute points; per clip + mean | — |
| Music attenuation | on music-only clips and labeled music-only windows: `20·log10(rms_in/rms_out)`, integrated over 400 ms frames | passthrough → 0 dB; known −12 dB synthetic → measured ±0.5 dB |
| Speech preservation | on speech-only controls: post-gate gain change in dB (must stay ≈ 0) | passthrough → 0 dB |
| RTF | wall time / audio duration, plus p50/p95 per clip | — |
| Peak memory | `ru_maxrss` of the worker process, plus sampled RSS | — |
| Artifact proxies | clipping ratio, max sample, dropout count, DC offset, spectral-flux outlier count vs input | passthrough → all zero |

## Outputs
* `eval/results/<run-id>/results.json` (raw, per clip per stage)
* `eval/results/<run-id>/report.md` (table + run config + git sha + model hashes)
* `eval/results/<run-id>/ab/<clip>/{input,output,residual,music_ref}.wav` — for your listening
* `eval/results/<run-id>/blind_key.json` — randomized A/B mapping for the blind review

## Mini-steps

- [x] 2.1 Runner skeleton: loads manifest, calls a `Pipeline` callable, writes JSON.
      check: `pytest tests/eval/test_harness.py` with `Passthrough`/`GainSeparator` over 3 clips.
- [x] 2.2 Metric implementations, each unit-tested against analytically known signals
      (sinusoid + silence + scaled copy; a −12 dB copy must measure −12 dB).
      check: `pytest tests/eval/test_metrics.py` — 14 tests.
- [x] 2.3 WER stage with Whisper; model caching; whole-clip scoring so a shifted timeline
      cannot inflate the number.
      check: identical input → identical output WER delta ≈ 0; a deliberately muted window
      → positive delta on 2 of 3 clips (see evidence).
- [x] 2.4 Report generator: markdown table, per-category breakdown, honesty fields
      (unverified rows, missing clips listed explicitly).
      check: `pytest tests/eval/test_results_report.py` — 7 tests.
- [x] 2.5 A/B export + blind key generation (randomized, seeded, key written separately).
      check: `test_blind_key.py` — mapping is a bijection, `A.wav`/`B.wav` never named after
      their contents.
- [x] 2.6 Baseline calibration: run the passthrough pipeline over the whole manifest.
      check: deltas ≈ 0, attenuation 0 dB ± 0.3, artifacts 0 → the harness is trustworthy.

## Evidence (filled while executing)

**2.1–2.5** `pytest tests/eval/test_metrics.py tests/eval/test_asr.py tests/eval/test_harness.py
tests/eval/test_blind_key.py tests/eval/test_results_report.py` → **45 passed** (harness files only);
whole suite after the task → **277 passed**.

**2.6a — passthrough over the whole manifest, no WER** (fast calibration of the level/artifact
metrics):

```
python -m eval.harness --manifest eval/manifest.json --pipeline passthrough --no-wer --no-ab
→ 50 scored, 21.42 min
  level change 0.000 dB on every clip · 0 dropouts · 0 introduced jumps
  0 clipped samples · 0 length mismatches · every clip bit-identical to its input
```

That is the check the plan asked for: with a pipeline that does nothing, every metric reads zero
or 0 dB, so a non-zero number later means the model did something, not the harness.

**2.6b — the harness can see damage** (negative control, because a harness that measures nothing
looks identical to one that measures perfection):

```
python -m eval.harness --pipeline mute --mute-at 5 --mute-ms 600 \
    --clips lec-en-01,lec-ar-01,spch-en-01 --model small
→ dropout detector: 1 event, 0.6 s on all three clips (language-independent)
→ WER delta: lec-en-01 +1.67 pt, spch-en-01 +3.57 pt, lec-ar-01 +0.00 pt
```

The Arabic clip is the interesting row: the muted window cost no *words* (its WER was 14.29 %
before and after, with different words wrong), while the dropout detector still saw the 600 ms
hole. That is exactly why both an intelligibility metric and a gap metric exist — priority 2
("no cuts") cannot be inferred from WER.

**2.6c — the full-manifest baseline with WER** (the number T3 will compare models against):

```
python -m eval.harness --manifest eval/manifest.json --pipeline passthrough --model small
→ 50 scored, 21.42 min, 4 min 46 s wall (Whisper included)
→ WER delta +0.00 points on all 40 scored clips (worst and best both +0.00)
→ 0 dropouts · 0 introduced jumps · 0 clipped samples · 0 length mismatches
→ 10 clips unscored for WER (the 8 music-only beds and 2 silences have no transcript), listed
  as "Not measured" rather than counted as zero
→ committed copy: docs/reports/harness-baseline.md
```

This is the number T3 will be compared against: any separator that comes out worse than
+0.00 points and 0 artifacts is doing harm, and the harness can now say by how much.

### Deviations recorded during the task

* **`spectral-flux outlier count` → `discontinuity count`.** A level-step detector measures the
  same thing (a click/splice the separator introduced) with a definition that can be tested
  analytically, instead of a spectral threshold with two arbitrary constants.
* **A/B files are `A.wav`/`B.wav`, not `input.wav`/`output.wav`.** Naming the files after their
  contents defeats the blind key the same run writes.
* **Test file is `tests/eval/test_harness.py`**, not `test_runner.py` as the plan first said: one
  name for the module and its tests.

## Notes
Full-manifest Whisper + model runs exceed the 5-minute shell cap; the harness supports
`--resume` (per-clip result cache keyed by input hash + config), and long runs are detached
to `eval/results/run.log` and polled.
