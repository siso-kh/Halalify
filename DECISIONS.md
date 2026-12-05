# DECISIONS

Running log required by the work statement (§9 rule 4). One entry per assumption,
deviation, or open question. Format: `D-xxx: title` + status + decision + why.

---

## D-001: Repository is the product shell, `voiceiso` is the engine package
**Status:** adopted
**Context:** repo `siso-kh/Halalify` currently contains only a README; the work statement
calls the product "Voice Isolation App".
**Decision:** keep the repo/product name `Halalify`; the Python package, CLI and Android
application id use `voiceiso`. If you want the product named differently, one commit changes it.

## D-002: Model weight licensing is a gating risk, not a footnote
**Status:** open — needs your decision
**Evidence:** Demucs source is MIT, but the author states (facebookresearch/demucs#327) that
the *pretrained weights* are "provided only for scientific purposes" and are not covered by
MIT; htdemucs was trained partly on MUSDB18-HQ (non-commercial) plus undocumented internal
data. Open-Unmix's umxhq weights are CC BY-NC-SA. MDX/BS-RoFormer weight dumps are generally
re-hosted without an explicit grant.
**Consequence:** research/benchmark use is fine; shipping an APK that bundles such weights is
legally unsafe.
**Options:** (a) Phase 1 research only, revisit licensing before any release (recommended for
now); (b) restrict candidates to weights with an explicit redistribution grant, accepting
lower quality; (c) plan a fine-tune on permissively licensed mixtures later (new scope).

## D-003: Evaluation audio cannot be committed
**Status:** adopted
**Decision:** commit the *manifest* (source URL, license, checksum, category, transcript) and
generators, never third-party audio. `eval/fetch_dataset.py` reproduces the set; audio lives
in `eval/data/` (gitignored). Self-generated mixes (speech + music we may use) are produced by
`eval/make_synthetic.py` and are reproducible offline from the fetched sources.

## D-004: A no-ML baseline is part of the comparison
**Status:** adopted
**Decision:** include a license-clean DSP baseline (center/spectral-based voice isolation) in
the harness. It calibrates the metrics, gives an always-available fallback, and bounds how
much the neural model actually contributes. It is a comparison candidate, not the product.

## D-005: Sensitivity levels map to explicit numeric parameters, not "vibes"
**Status:** adopted
**Decision:** Gentle / Balanced / Strict are presets over measurable controls (residual-music
gate threshold, amount of vocal-stem blend, post-filter strength, minimum gain floor). Each
preset is stored in one config table, versioned, and reported in the benchmark table so a
listener can map "Strict" back to numbers.

## D-006: Timeline preservation is enforced by construction and asserted by test
**Status:** adopted
**Decision:** decode is streamed, the chunker returns sample-exact windows with overlap-add
(COLA) cross-fades, and the encoder writes exactly `ceil(duration·sr)` samples. Pipeline tests
assert sample-exact length and a cross-correlation peak at zero lag versus the input.

## D-008: Sung nasheed is voice to preserve, not music
**Status:** adopted (your answer: simplest now, revisit later)
**Decision:** nasheed clips are labeled voice-positive; the gate must not attenuate sustained
pitched vocals, only the instrumental bed. This is also the model's natural behaviour (the
vocal stem keeps sung voice), so it is the least extra work. A separate "speech-only" preset
that strips singing is deferred; recorded here as a candidate Phase-1.5 addition.
**Consequence:** attenuation on nasheed clips will be lower than on instrumental-only material;
the benchmark report separates that category instead of hiding it in the average.

## D-009: Long benchmarks run on your machine, the engine is built here
**Status:** adopted
**Decision:** T3 and full-set evaluations are produced by the same harness everywhere, with a
reproducible one-command runner, per-clip result caching, and `--resume`. I run smoke and
stratified-subset runs here (2 vCPU / 4 GB, 5-minute shell cap); you run the full benchmark on
a stronger machine and commit/paste `eval/results/<run-id>/results.json`. I write the report
from that JSON, with the machine printed in the table header.
**Consequence:** every reported number carries its machine and clip set; no number is invented
or extrapolated from the subset.

## D-010: Licensing stance for Phase 1
**Status:** adopted
**Decision:** personal/research use for now. Benchmark freely, but the engine's separator is a
swappable backend and every model row carries a license verdict
(`redistributable` / `research-only` / `unknown`). No APK is described as publishable while it
bundles research-only weights; a licensing pass is a release blocker, not a Phase-1 blocker.

## D-011: Evaluation audio is permissive corpora + self-generated music
**Status:** adopted
**Decision:** speech from CC0/CC-BY corpora, music from self-synthesized beds and CC0 sources,
mixes generated at controlled SNR. Manifest + fetch script committed, audio gitignored (D-003).
Arabic/nasheed realism is the acknowledged gap; you can drop in real clips later and the
manifest will mark them as user-provided.

## D-012: Android toolchain at T6
**Status:** adopted (your question: "why java?")
**Clarification:** Java is not the app's language — the app is Kotlin. A JDK is required because
Android builds run Gradle on the JVM, and the Android SDK build-tools (aapt2, d8) are Java
programs. The SDK itself is a plain zip from Google (command-line tools), so it can be installed
here without root, ~2–3 GB on a 10 GB disk.
**Decision:** at T6 I install JDK + `cmdline-tools` locally and build the debug APK here if disk
allows; you do not need to paste anything. If the install proves impossible in this container,
I will tell you exactly which SDK path to provide. On-device behaviour stays unverifiable here
regardless (no `/dev/kvm`, no phone).

## D-013: ffmpeg comes from a local static build
**Status:** adopted (environment constraint)
**Cause:** `sudo` is disabled in this container (`no new privileges`), so `apt-get install ffmpeg`
is impossible. `scripts/setup_ffmpeg.sh` downloads a static 7.0.2 build into `.tools/`
(gitignored); `voiceiso.audio.ffmpeg` resolves env override → `.tools/` → `PATH`.
**Consequence:** CI uses the runner's ffmpeg; no binary is committed. Reproduce with one script.

## D-014: Silence is a pipeline case, not a probe rejection
**Status:** adopted (deviation from T0 step 0.4 wording)
**Decision:** `probe()` accepts silent files (they are decodable); the pipeline must pass silence
through without amplifying noise or emitting NaN, and that is asserted in T4. F7's "fail
gracefully on silent" is satisfied at output level (a clean silent/near-silent result + notice)
rather than by refusing the file, which would be unhelpful for real recordings with silent
intros.

## D-007: Verification is honest about this machine's limits
**Status:** adopted
**Decision:** anything that needs a phone, an emulator, or a human ear is reported as
unverified, with the exact command/artifact for you to run. No metric is reported without the
harness output that produced it.
