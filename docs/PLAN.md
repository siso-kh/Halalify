# Voice Isolation App — Execution Plan (Phase 1)

Derived from `Voice Isolation App Work Statement (Phase 1).md`.
This file is the master plan. Per-task executable checklists live in `docs/tasks/T*.md`
and are the single source of truth while a task is in progress.

## 1. Product

Take an audio/video file → return a voice-only file (same duration, same sample rate)
with music, beats and instrumental beds removed, keeping speech clear and gap-free.

Priority order on every trade-off: **1) speech clarity → 2) no cuts/gaps → 3) music removal → 4) speed.**

Phase 1 means: reference Python engine + evaluation evidence + a minimal offline Android app.
System-wide capture and real-time playback are Phase 2 and are not built here.

## 2. Repository layout (target)

```
docs/
  PLAN.md                  this file: phases, gates, branch policy
  WORKFLOW.md              branch-per-task protocol, mini-step rule, test policy
  ENVIRONMENT.md           what this machine can and cannot verify (measured)
  tasks/T0..T7.md          mini-steps, updated as work happens
  reports/                 benchmark report, quality-delta report, device test report
DECISIONS.md               every assumption + open question (work statement rule 4)
voiceiso/                  Python reference engine (package)
  audio/probe.py           ffprobe metadata + validation (F7)
  audio/decode.py          streaming ffmpeg → float32 PCM, resample to model rate
  audio/chunker.py         overlapping windows + phase-safe cross-fade stitch (F2)
  models/base.py           Separator protocol (chunk in → chunk out; streaming-ready)
  models/demucs_backend.py htdemucs vocals stem
  models/dsp_backend.py    no-ML fallback (license-clean) for comparison/baseline
  postprocess.py           residual-music gate with smooth fades, loudness match
  pipeline.py              orchestration, progress, cancellation, atomic output
  output.py                WAV/MP3 encode + video remux (F6)
  cli.py                   `voiceiso` CLI (T4)
eval/
  manifest.json            50+ clip manifest (T1)
  fetch_dataset.py         pinned downloads + checksums (audio never committed)
  make_synthetic.py        self-owned mixes: speech + music, controls
  harness.py               T2: WER, attenuation, RTF, peak RSS, A/B exports
  report.md                generated results table
android/                   Kotlin app (T6): SAF picker, sensitivity, progress, A/B, save
tests/                     pytest: unit + pipeline integration with a fake separator
```

## 3. Branch & test policy (applies to every task)

* **`feat/*` → `dev` → `main`.** One task = one branch off `dev`: `feat/T1-eval-dataset`,
  `feat/T2-eval-harness`, `feat/T3-model-benchmark`, `feat/T4-reference-pipeline`,
  `feat/T5-model-optimization`, `feat/T6-android-app`, `feat/T7-hardening`. `T0` scaffolding
  is merged into `dev`.
* `dev` is the integration branch: a task merges there once its tests are green and the
  acceptance evidence is in its task file. `main` receives `dev` only when the app runs end
  to end; each such merge is logged in `CHANGELOG.md`.
* Every commit on every branch is pushed as soon as it exists (`origin` = the backup).
  Full rules and merge mechanics: `docs/WORKFLOW.md`.
* Every feature is functional through a real entry point (CLI command and/or app screen),
  not just a library function: each task's definition of done names that entry point.
* Tests are not optional and are not written after the fact to fit the result:
  * `tests/unit/` — fast, no model weights, no network (chunker, resampler, gate, loudness,
    cancel, error paths, output naming).
  * `tests/pipeline/` — end-to-end with a deterministic fake separator; asserts duration
    equality, sample alignment, no NaN/clipping, cancel leaves no partial output.
  * `tests/eval/` — harness math on synthetic signals (known attenuation → measured dB).
* `pytest -q` must pass on every branch. Anything requiring weights is marked
  `@pytest.mark.slow` and run explicitly, not in the default suite.
* Commit small, one mini-step (or one coherent group) per commit.

### The mini-step rule you asked for

Before any code in a task:
1. Write/extend `docs/tasks/TX-...md` with numbered mini-steps, each with its own
   *change*, *check*, and *done-when*.
2. Work one mini-step at a time; tick it and record the check output ("`pytest -q` → 24 passed").
3. On an error: fix inside the current mini-step, or record a re-plan inline
   (`deviation: ...`) and continue — no silent scope drift.
4. On a *major* change (different model family, different output format, changed acceptance
   criteria, extra dependency with license impact): stop, write the options + my
   recommendation in `DECISIONS.md`, and ask you before implementing.

## 4. Phases and gates

**Phase 0 — scaffolding (T0).** Package skeleton, CLI stub, pytest config, CI, docs.
Gate: `voiceiso --help` works, `pytest -q` green, tests for chunker math exist.

**Phase 1 — measurement first (T1, T2).** Dataset + harness before any model choice.
Gate: `python -m eval.harness --manifest eval/manifest.json` prints a full table for a
trivial baseline (passthrough) and for one real model, and exports A/B pairs.

Rationale: the work statement's targets are comparative. Without the harness, any quality
claim is an opinion. The passthrough baseline also calibrates the metrics (its WER delta
must be ~0 and its attenuation 0 dB).

**Phase 2 — model selection (T3).** Run candidates through the harness, record license
evidence per model file, rank, recommend.
Gate: `docs/reports/benchmark.md` with numbers produced by the harness on this machine.

**Phase 3 — the product engine (T4).** Full pipeline + 3 sensitivity levels + video input.
Gate: F1–F7 demonstrably satisfied by tests; section 4 targets measured on desktop.

**Phase 4 — mobile model (T5).** Export chosen model to ONNX, quantize, parity-check,
prove WER delta ≤ 1 point; record model size and license.
Gate: mobile-ready model + `docs/reports/quality-delta.md`.

**Phase 5 — Android app (T6).** Offline, file in / processed out, playback, sensitivity.
Gate: builds; device verification per `docs/reports/device-test.md` (see limitation below).

**Phase 6 — hardening (T7).** Long files, low storage, throttling, backgrounding, corrupt input.
Gate: no crashes, no truncated outputs, evidence table.

## 5. Environment reality check (details in `docs/ENVIRONMENT.md`)

Measured on this workspace: 2 vCPU, 4 GB RAM, ~10 GB free, no GPU, no ffmpeg yet,
no Java/Android SDK, **no `/dev/kvm` (so no Android emulator)**, shell commands capped at
5 minutes (long runs must be detached to a log and polled).

Consequences, stated up front rather than discovered later:

| Task | Fully doable here | Needs your input / another machine |
| --- | --- | --- |
| T0, T1 (manifest + synthetic mixes) | yes | real-music breadth (licensing) |
| T2 harness | yes | — |
| T3 benchmark | partly: 2–4 candidates on a reduced clip set; full set is many hours on 2 cores | full-set benchmark on a faster machine if you want it fast |
| T4 reference pipeline | yes | — |
| T5 ONNX export/quantize | yes (moderate disk/time) | — |
| T6 Android | source, Gradle config, unit tests | APK build needs SDK (~2–3 GB), **on-device/emulator verification is impossible here** |
| T7 hardening | desktop parts yes (long file, corrupt input, low storage simulated) | thermal/battery/backgrounding need a real phone |

Acceptance criteria that this machine cannot verify will be reported as *unverified*,
never as passed.

## 6. Quality metrics as implemented (T2 definitions)

* **WER delta** — transcribe input and output with Whisper (`faster-whisper`, CPU int8),
  score word error rate against the clip's reference transcript, compare to the input's own
  WER; report absolute delta in points (work statement: ≤ 3).
* **Music attenuation** — on music-only segments (controls and pre-roll/tails), compute
  `20·log10(rms_in / rms_out)`; Balanced ≥ 20 dB, Strict ≥ 30 dB.
* **Artifacts** — automated proxies (clipping rate, spectral-flux outliers, unexplained
  dropouts, DC offset) narrow the set; the 90% blind-listening criterion is human and will
  be run by you on exported A/B pairs. I will not claim it.
* **RTF** — wall time / audio duration; target ≤ 0.5 on the reference phone (desktop RTF is
  reported separately and is not a substitute).
* **Peak memory** — `ru_maxrss` / RSS sampling; target < 500 MB on device.

## 7. Key risks carried from the work statement

1. **Model licensing (blocking for distribution).** Demucs code is MIT but the author states
   the pretrained weights are *"provided only for scientific purposes"* and not under MIT.
   Similar ambiguity surrounds MDX/BS-RoFormer weight dumps. This does not block Phase 1
   research, but it blocks shipping an APK with those weights. See D-002.
2. **Dataset licensing.** No music can be redistributed without a license; the eval set must
   be reproducible from pinned, redistributable sources plus self-generated mixes.
3. **CPU-only tuning bias.** Sensitivity thresholds tuned on 2 cores may differ on-device;
   T5/T6 re-check attenuation on the exported model.
4. **Arabic/nasheed material is scarce** in permissive corpora; the set needs explicit
   sourcing decisions (D-003).

## 8. What is explicitly *not* planned

System-wide capture, playback capture, foreground services, iOS, browser extension,
streaming of other apps' audio, accounts, cloud processing, analytics, monetization.
