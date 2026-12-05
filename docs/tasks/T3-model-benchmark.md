# T3 — Model benchmark and selection

**Branch:** `feat/T3-model-benchmark` · **Depends on:** T2 · **Gate:** ranked report + written justification

Acceptance: ranked comparison of ≥ 3 candidates with quality, speed, size, license; recommended model.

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

## Exits
A chosen model, a documented license verdict, and a measurable reason — or a clear
statement that the desktop targets are not reachable with any candidate tested.
