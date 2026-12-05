# T5 — Model optimization and mobile export

**Branch:** `feat/T5-model-optimization` · **Depends on:** T4 · **Gate:** mobile-ready model + quality-delta report

Acceptance: quantized/exported model whose WER change vs. full model is ≤ 1 point.

## Mini-steps

- [ ] 5.1 Export path: chosen model → ONNX (opset 17). htdemucs needs the known
      STFT/MHA/pos-embed/segment patches; use an established exporter rather than a hand-rolled
      `torch.onnx.export`. Record the exact tool, version, and patches used.
      check: parity test — ONNX vs PyTorch output on a fixed chunk, max abs difference logged,
      spectral correlation > 0.999.
- [ ] 5.2 Build variants: fp32, fp16, int8 (dynamic and static where calibration data allows).
      check: each variant loads and runs in `onnxruntime` CPU; size + latency table.
- [ ] 5.3 Quality delta: run the harness on the calibrated subset through the ONNX path for
      each variant → WER delta, attenuation delta, artifact proxies.
      check: `docs/reports/quality-delta.md`; if int8 loses > 1 WER point, fall back to fp16
      and say so.
- [ ] 5.4 Metadata + license bundle: `models/MODELS.md` with hashes, sizes, license verdict,
      attribution text; `.gitignore` for large binaries + a fetch/export script.
      check: `python -m voiceiso.tools.verify_models` recomputes hashes.
- [ ] 5.5 Integrate the ONNX path into the engine as a selectable backend
      (`--backend onnx`) and assert numerical parity with the torch path in a pipeline test.
      check: `pytest tests/pipeline/test_onnx_backend.py -m slow`.
- [ ] 5.6 Android packaging contract: input/output tensors, sample rate, chunk length,
      normalization constants, fixed chunk or dynamic? Documented in
      `docs/mobile-model-contract.md` — this is the spec T6 codes against.
      check: a Python reference test drives the contract exactly as the app will.

## Risk
Int8 quantization of a hybrid transformer model often costs more than 1 WER point; the
export-fp16-first order is deliberate. If nothing meets the delta, report best achieved + cause
(work statement rule 5) and let you choose the fallback.
