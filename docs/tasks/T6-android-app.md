# T6 — Android app (minimal, offline)

**Branch:** `feat/T6-android-app` · **Depends on:** T5 · **Gate:** builds; offline device test documented

Acceptance (work statement): minimal UI — pick file, sensitivity, process with progress,
play before/after, save output; works offline in airplane mode on 3 reference devices.

**Devices available (D-030): one phone.** The three-device criterion is verified as three labelled
tiers instead of three imaginary phones: (1) your phone, offline — the full checklist, the only row
that may say "offline device test passed"; (2) two AVD profiles on your own computer (API 26 low-RAM,
API 34) — install/launch/process/UI smoke checks, reported as *emulator, not a device*; (3) a second
and third physical device deferred, with the report saying "1 of 3 physical devices". No RTF, memory
or battery claim is made from an emulator.

## Honest constraint
This workspace has no Java, no Android SDK, and no `/dev/kvm` (no emulator). I can write and
unit-test the app, and produce the Gradle configuration; **I cannot run it, and I cannot verify
"works on 3 devices"**. That verification is yours, using the checklist I produce. Reported as
unverified until you run it — see D-007.

## Stack
Kotlin, Jetpack Compose, minSdk 26 / target 34, `onnxruntime-android` (NNAPI + XNNPACK,
CPU fallback), Media3/ExoPlayer for A/B playback, Storage Access Framework for pick/save,
`ViewModel` + coroutines; processing on a bounded dispatcher, cancel via `Job.cancel()`
cooperative checks between chunks. No network permission in the manifest at all (F4 enforced
by absence, not by policy).

## Screens
1. **Pick** — choose audio/video file, show duration/format, sensitivity selector (3 presets).
2. **Process** — progress (chunk n/N + %), cancel, elapsed; warning if the file is long.
3. **Result** — A/B toggle (original / isolated), waveform-ish progress seek, save to storage.

## Mini-steps

- [ ] 6.1 Gradle project skeleton + Compose navigation + build variants (debug/release).
      check: `./gradlew :app:assembleDebug` documented; CI job compiles on a runner with the SDK
      (here: verified by code review + `gradle :app:tasks` if the toolchain can be installed).
- [ ] 6.2 Audio I/O: SAF picker, `MediaExtractor`/`MediaCodec` decode to float32 PCM,
      resample to model rate (Kotlin), 16-bit WAV writer.
      check: JVM unit tests for the resampler and WAV writer (golden headers, sample count).
- [ ] 6.3 Engine port: chunker, model session (ONNX Runtime Android), gate, stitch, loudness —
      port of the Python reference with the same constants.
      check: instrumented test comparing a 3-clip output to a checked-in Python reference
      fingerprint (correlation > 0.99) — runs on your device, documented as such.
- [ ] 6.4 Progress + cancel + no partial output (temp file + atomic move).
      check: unit test for cancel path; device test step in the checklist.
- [ ] 6.5 A/B playback and save.
      check: device test checklist steps.
- [ ] 6.6 Verify no network permission, no analytics, no internet at runtime.
      check: `aapt dump permissions` (in device checklist) + manifest review in CI script.
- [ ] 6.7 `docs/reports/device-test.md`: devices table in D-030's three tiers (one phone + two
      AVD profiles, each labelled), install steps, airplane-mode checklist, expected results, and a
      slot for the results you provide. Stated up front as "1 of 3 physical devices".
- [ ] 6.8 APK build instructions + release config (R8 keep rules for ORT, no signing keys in repo).
      check: build succeeds on a machine with the SDK (you or CI). The publishable variant does not
      exist until D-002's licence pass is done: htdemucs weights are `research-only`, so this is a
      research build and signing/publishing stay out of scope.

## Exits
A buildable, self-contained app + a test report template you can complete in minutes per device.
