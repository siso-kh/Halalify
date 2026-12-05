# T2 — Evaluation harness

**Branch:** `feat/T2-eval-harness` · **Depends on:** T1 · **Gate:** one command → results table + per-clip outputs

Acceptance: one command produces a results table and per-clip outputs.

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

- [ ] 2.1 Runner skeleton: loads manifest, calls a `Pipeline` callable, writes JSON.
      check: `pytest tests/eval/test_runner.py` with FakeSeparator over 3 clips.
- [ ] 2.2 Metric implementations, each unit-tested against analytically known signals
      (sinusoid + silence + scaled copy; a −12 dB copy must measure −12 dB).
      check: `pytest tests/eval/test_metrics.py`.
- [ ] 2.3 WER stage with Whisper; model caching; segment-level alignment so a shifted
      timeline does not inflate WER unfairly (it is measured on the whole clip).
      check: identical input → identical output WER delta ≈ 0; deliberately clipped audio
      → positive delta.
- [ ] 2.4 Report generator: markdown table, per-category breakdown, honesty fields
      (unverified rows, missing clips listed explicitly).
      check: report renders for a 3-clip subset; categories with no clips are marked.
- [ ] 2.5 A/B export + blind key generation (randomized, seeded, key written separately).
      check: `test_blind_key.py` — mapping is a bijection, key does not leak into filenames.
- [ ] 2.6 Baseline calibration: run the passthrough pipeline over the whole manifest.
      check: deltas ≈ 0, attenuation 0 dB ± 0.3, artifacts 0 → the harness is trustworthy.

## Notes
Full-manifest Whisper + model runs exceed the 5-minute shell cap; the harness supports
`--resume` (per-clip result cache keyed by input hash + config), and long runs are detached
to `eval/results/run.log` and polled.
