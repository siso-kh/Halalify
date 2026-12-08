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
**Status:** decided (2026-12-08, delegated): option (a) — research/benchmark now, licence pass is a release gate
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

**Decided: option (a)**, with the gate made concrete instead of trusting good intentions:
* Every model row already carries a licence verdict (`docs/reports/model-licenses.md`), and the
  release build variant (T6.8) does not exist until the pass is done — a `research-only` weight
  cannot reach an APK that is described as publishable, and no APK is published before it.
* The release path is a **swap**, not a rewrite: the separator sits behind the registry and the
  `Separator` protocol, so replacing htdemucs with a permissively licensed checkpoint is one
  registry entry plus a re-run of the same harness. The MIT DSP baseline stays as the only
  always-shippable fallback.
* The licensing pass is a **release blocker**, not a Phase-1 blocker: Phase 1 is research, its
  numbers are comparative, and a lower-quality permissive model would make them describe a product
  nobody would ship.

**Why (a) over (b):** (b) would give up 40–60 dB of measured music removal today for a licence the
Phase-1 build cannot use yet (there is no release), and every later number would be measured on a
model already chosen for legal rather than quality reasons. (c) — fine-tuning on permissively
licensed mixtures — is the most defensible end state but is new scope and needs licensed mixture
data we do not have; it is recorded as the Phase-2 candidate, and nothing in T4–T6 depends on it.
**Consequence for the app:** D-028/T6 build against `htdemucs` (research-only) as the *engineering*
target, and T6.8 leaves signing and publishing out of scope until the pass is done. If the pass
fails, the app ships the DSP baseline or waits — that is stated in the T6 exit criteria now.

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

## D-015: Branch model — `feat/*` → `dev` → `main`, everything pushed
**Status:** adopted (your instruction, 2026-12-05)
**Decision:** one branch per task, cut from `dev`; a task merges into `dev` when its tests are
green and its evidence is recorded; `dev` merges into `main` only when the app runs end to end
(merge logged in `CHANGELOG.md`). Every commit is pushed to `origin` immediately, so the remote
is always a complete backup and a task can be reviewed without a patch file. No force-pushes.
**Consequence:** `feat/T0-scaffolding` is merged into `dev` and both are on GitHub. `main` still
holds only the initial README until a task produces something runnable end to end — it is
deliberately not a "current state" mirror.

## D-016: Eval speech comes from two pinned, permissive corpora
**Status:** adopted; one open gap (nasheed, see D-017)
**Decision:** English from **LibriSpeech** (OpenSLR SLR12, `dev-clean`, CC BY 4.0) and Arabic from
**ClArTTS** (MBZUAI, HuggingFace, CC BY 4.0, studio Modern Standard Arabic, test split ≈ 205
utterances of 1.8–12.8 s). Both allow commercial use with attribution, which keeps the eval set
inside D-010's stance. Attribution goes in `eval/sources.json` and in `docs/reports/dataset.md`.
**Rejected:** Common Voice (CC0 but its datasheet forbids re-hosting/re-sharing and the download
now sits behind Mozilla Data Collective accounts → not reproducible by a script); MediaSpeech
(CC BY 4.0 on the card, but the audio is scraped from YouTube, so the licence cannot cover the
underlying rights — the trap named in D-010's provenance concern); QASR, SADA, Mixat,
Casablanca (non-commercial or ND).

## D-017: Music and mixes are generated by us; nasheed needs your clips
**Status:** adopted, with an open question for you
**Decision:** soundtrack material is **synthesised** (drums/bass, pad/chords, Karplus–Strong
plucked "oud", bowed strings) so it is fully owned and deterministic: no music licence, exact
SNR, exact ground truth. Phone-style clips are produced by degrading real speech (8 kHz round
trip, clipping, room noise). Music-only and speech-only controls are generated too.
**Gap:** realistic **sung Arabic nasheed** cannot be synthesised credibly. Options: (a) you drop
4–6 real nasheed clips into `eval/local/` (manifest fragment + licence note), (b) T1 ships
without that category and the report states it as unmeasured, (c) defer the category to a later
task. My recommendation is (a), with (b) as the automatic fallback so T1 never blocks.
**Consequence:** the dataset is honest about realism — the report separates "real speech" from
"synthetic bed" categories instead of averaging them into one flattering number.

## D-018: Eval data lives in the repo as gitignored, regenerable bytes
**Status:** adopted
**Decision:** `eval/data/` (audio, archives, decoded segments) is gitignored and rebuilt by
`python -m eval.fetch` + `python -m eval.make_dataset`. Budget: LibriSpeech `dev-clean` 337 MB
archive (≈ 700 MB decoded), ClArTTS test parquet ≈ 60 MB, our generated beds/mixes < 200 MB —
about 1.2 GB, inside the workspace's 8 GB and the 4 GiB checkpoint limit. `VOICEISO_EVAL_DATA`
overrides the location for machines with more room.
**Consequence:** a fresh clone reproduces the set with two commands; nothing third-party is
committed (D-003 stands).

## D-019: `pyarrow` is an eval-only dependency
**Status:** adopted
**Decision:** ClArTTS ships as parquet; reading it needs `pyarrow` (Apache-2.0). It goes in the
`eval` optional extra (`pip install -e ".[eval]"`), never in the engine's runtime dependencies,
so the shipped app and the reference engine stay light. Tests that need it are skipped with a
clear message when the extra is absent.

## D-020: The sung-nasheed category is dropped from the evaluation set
**Status:** adopted (your decision, 2026-12-05)
**Context:** no permissively licensed sung-Arabic material exists that a script can fetch, and
synthesised singing would not test what the category is for. D-017 had proposed you supply clips.
**Decision:** the category is removed from the coverage matrix; T1 delivers 50 clips across eight
categories. `docs/reports/dataset.md` and every benchmark state that sung voice is out of scope.
**Consequence:** a model that attenuates singing is not caught by this eval set. If sung material
matters later, a new category can be added without touching the schema beyond one row, and the
matrix targets move with it.

## D-021: The Arabic bank is capped at 45 segments by corpus size
**Status:** adopted (deviation from the plan's "≥ 60 per language")
**Cause:** ClArTTS's test split is 205 utterances totalling ≈ 12.8 min of speech; at the plan's
12 s minimum segment length that is 45 segments, and short segments are not padded with silence
because silence would weaken the WER signal.
**Consequence:** English 60 segments (22.6 min), Arabic 45 (14.8 min) — still far more than the
≈ 20 Arabic clips × 15 s the matrix needs. If Arabic coverage later needs to grow, `train`
shards of ClArTTS add ~9.5 k utterances for the same licence, at a ~3 GB download.

## D-022: Your own recordings are committed under `eval/local/` (D-003 carve-out)
**Status:** adopted (your choice, 2026-12-05)
**Context:** D-003 says evaluation audio is never committed, because it is either third-party or
regenerable. Real nasheed/live material is neither: it cannot be synthesised credibly and no
permissive corpus offers it. Without a place for it, every realism gap in the set stays open.
**Decision:** `eval/local/` is the one committed audio folder. You drop 10–60 s mono/stereo
WAV/FLAC clips there (≤ 20 MB each, ≤ 60 MB total) plus one entry per file in
`eval/local/index.json` naming the licence you grant, the language, and optionally the content
(`nasheed`, `crowd`, …). `eval/local.py` validates each entry against the same manifest schema,
hashes the file, and emits a fragment that `build_manifest.py` merges (step 1.6). Such clips
carry `source_url: "user-provided"` — the only non-URL source the schema accepts — and
`path: "eval/local/…"`; both rules are enforced, so committed audio cannot hide in the
gitignored data root and a generated clip cannot claim to be user-provided.
**Category:** `user-recorded` (prefix `usr`) has **no target**: it is reported as its own row,
so adding or removing clips never changes the 50-clip matrix, and `--strict` stays green.
A user clip may instead be declared as a real matrix category when it genuinely fills that quota.
**Consequence:** D-003 holds for third-party and generated audio (still never committed), the
repository gains a small amount of real audio that a fresh clone can only get from git, and the
report must separate user-recorded rows from the synthetic ones — no blending them into one
attractive average. Third-party audio without a publishable licence stays forbidden.

## D-023: Generated clips name this repository as their source, never a corpus
**Status:** adopted (implementation of T1 step 1.6)
**Context:** `eval/manifest.json` requires a `source_url` and a licence for every clip, because a
number measured on a clip with unknown provenance cannot be published. A generated bed has no
upstream: it was synthesised from a seed (D-017). Copying a corpus URL onto it, or inventing a
plausible one, would make the manifest claim a provenance the audio does not have.
**Decision:** clips produced by `eval.music` / `eval.mix` carry
`source_url: "https://github.com/siso-kh/Halalify"` and a licence string that says they were
generated by this repository with no third-party material. Clips built from speech keep the
corpus URL and licence from `eval/sources.json`, with the generated music noted in the licence
text. The recipe (generator, seed, bed id, source segment) remains the precise provenance.
**Consequence:** the report's licence table has one honest "generated" row instead of a
borrowed attribution, and the schema keeps accepting http(s) URLs only, so this is a convention
that is visible in every entry rather than a schema exception.

## D-024: Reference text is stored raw and normalised when it is scored
**Status:** adopted (implementation of T1 step 1.6)
**Context:** WER compares strings, so punctuation, case and Arabic diacritics must be removed
before comparing — but the manifest is also the only copy of the corpus reference, and a
normalised copy would be a lossy edit of someone else's transcript.
**Decision:** `eval/manifest.json` stores the transcript exactly as the corpus provides it.
`eval/normalize_text.py` is the single rule set applied to both reference and hypothesis at
scoring time (T2), so the two sides can never be normalised differently.
**Consequence:** the reference stays verifiable against the corpus and the rules stay testable in
one place; a change to normalisation changes every reported WER, so it is a versioned decision,
not a local tweak.

## D-025: WER backend for the harness — faster-whisper `small` (int8, CPU)
**Status:** accepted (2026-12-06) — faster-whisper now; a backend comparison is planned as its own
benchmark before T5 (see *Follow-up* at the end)
**Context:** "speech clarity" is priority 1 in the work statement, and its metric is WER delta
between the input and the output. That needs an automatic transcriber that handles both English
and Arabic. The harness must be reproducible months later, and the weights must be legally usable
for research now and re-examined before distribution (D-002).
**Options:**

| Option | Licence | Size | Why / why not |
| --- | --- | --- | --- |
| **a. `faster-whisper` + CTranslate2, Whisper `small` multilingual, int8** | MIT code, MIT weights | ~250–500 MB, downloaded once into `eval/models/` (gitignored) | same numbers as OpenAI Whisper, 4× faster on CPU, one model covers en + ar |
| b. `whisper.cpp` + GGML weights | MIT | similar | needs a prebuilt binary or a compiler, and its segment output has to be re-plumbed for our API |
| c. Vosk small models | Apache-2.0 | smallest | noticeably weaker on noisy/band-limited Arabic, so the WER would measure the recogniser rather than the separator |
| d. proxy only (STOI/PESQ) | MIT | tiny | no WER at all; the work statement's acceptance criterion is a WER delta, so this cannot replace it |

**Recommendation:** option **a**. `small` is the smallest Whisper size that is usable on both
languages; int8 keeps it inside this machine's 4 GB. It is a **development-time** dependency
only — the Android app never ships it and never needs the network at runtime.
**Cost:** one ~250–500 MB download; about 90 minutes for a full 50-clip run on 2 vCPU
(input + output at 21.4 min each), so runs are detached and resumable (T2 plan).
**Consequence if accepted:** T2 pins the model name and revision in every run config, reports WER
per clip and per category, and the same protocol lets T3 compare separation models without
touching the metric code. If you prefer another backend, only `eval/asr.py` changes.

**Outcome:** implemented in `eval/asr.py` (step 2.3). `small` int8 downloaded 464 MB into
`eval/models/` (gitignored), one clip pair transcribes in a few seconds on 2 vCPU, and the
passthrough baseline returns +0.00 WER points on every clip, which is the calibration the
harness needed.

**Follow-up (built and measured, T3 step 3.0 → `docs/reports/asr-backends.md`):** three backends
compared on the 12-clip T3 subset (9 clips with transcripts), 4 vCPU / 8 GB, whole-clip decoding,
WER normalised on both sides.

| backend | WER en | WER ar | WER all | RTF p50 | load | peak RSS | disk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **faster-whisper `small` int8** | **16.3 %** | **33.3 %** | **20.6 %** | 0.141 | 1.10 s | 1625 MB | 927 MB |
| whisper.cpp `base` | 19.6 % | 53.0 % | 27.9 % | **0.067** | 0.10 s | 722 MB | 141 MB |
| Vosk (en + ar models) | 28.1 % | 41.7 % | 31.5 % | 0.093 | 0.69 s | 1034 MB | 68 MB + 666 MB |

**Result — faster-whisper `small` stays the harness's WER backend.** It has the lowest WER in every
category measured (`news-bed` 1.6 %, `speech-only` 6.0 %, `lecture-music` 7.9 %, `phone-noisy`
12.4 %, `conversation` 47.2 %, `spoken-instruments` 64.7 %), which matters because the harness
measures *deltas*: a weaker recogniser injects its own errors into both sides and buries the
separator's damage in noise. whisper.cpp `base` is the fastest (0.067 RTF) and smallest (141 MB)
but costs 20 points of Arabic accuracy, so it is kept as the fallback runtime and the plausible
mobile path for T5 — not as the measuring stick.

**Consequence for reporting:** Arabic absolute WER differs by 20 points between backends, so WER is
reported per language and never pooled into one headline number; an Arabic delta of a point or two
is inside the recognisers' disagreement and is not evidence on its own.
**What would change the choice:** a backend that beats faster-whisper `small` on both languages, or
a `medium`/`large` that fits this machine's time budget and moves Arabic WER materially.

## D-026: Two hard clips in the ASR benchmark are hard inputs, not a broken reference
**Status:** accepted (2026-12-06)
**Context:** after step 3.0, `conv-en-01` and `inst-ar-01` scored 47–97 % WER on **all three**
backends, which looks like a corrupt transcript or a broken metric. Both are in the T3 subset, so
every model comparison would inherit the doubt.
**Options:**

| Option | What it would mean | Why / why not |
| --- | --- | --- |
| a. **Rebuild the reference / rewrite the scoring rule** | change the eval set or the metric until the number looks better | rejected: the eval set is never tuned against a model (D-003/D-019), and the references were verified, not assumed |
| b. **Drop the two clips** | a cleaner-looking table | rejected: they are the only conversation and Arabic spoken-instruments rows in the subset; dropping them hides the two hardest conditions the product must survive |
| **c. Measure why, then keep both and say so** | decompose the clip, attribute the number, record a caveat | chosen |

**Evidence** (`docs/reports/hard-clips-diagnosis.md`, re-runnable with
`python -m eval.asr_diagnose --report`; every stem scored against *its own* transcript):

* `conv-en-01`: source A alone **4.88 %**, source B alone **9.30 %** — the reference matches its
  audio. The two voices summed in one channel, with the music removed, already score **48.00 %**,
  and adding the bed moves it between 40 and 50 % either way. The clip is a single-channel mix of
  two simultaneous speakers; no single-stream transcript can reproduce either order or both
  voices, so this is a property of the mix.
* `inst-ar-01`: the dry Arabic stem scores **14.71 %**, then **23.53 %** at +10 dB SNR, **70.59 %**
  at 0 dB and **120.59 %** at −5 dB with the same plucked-oud bed. The clip is recorded at 0 dB
  (bed as loud as the speech) by design; the 64.7 % is the acoustic cost of that level.

**Decision:** keep both clips, keep the WER definition (the harness always scores a *delta* against
the same input, so a clip that starts at 65 % is still a usable measurement). `eval/asr_benchmark.py`
derives a `caveats` list **from each clip's recipe** (`overlap: true`, `snr_db <= 0`) and the
generated report renders them, so the reason travels with the number; nothing is keyed to clip ids.
The diagnosis tool scores a stem against its own transcript, never against the other speaker's words.
**Consequence:** the conversation absolute WER is not evidence about a recogniser or a transcript,
and no separator is expected to "fix" it; T4/T5 decisions are made on deltas. If speaker-aware
scoring is ever needed, the honest upgrade is diarisation + cpWER, which is out of Phase 1 scope.

## D-027: Neural separators are benchmarked at their native segment, not at the app's 480 ms chunk
**Status:** accepted (2026-12-06)
**Context:** the separator contract is per chunk, and the product's chunk is 480 ms
(`base.DEFAULT_CHUNK_MS`). htdemucs was trained on 39/5 s = 7.8 s segments and its transformer
attends across the whole segment; a 480 ms chunk is out of distribution and would measure the
wrapper's chunking, not the model.
**Options:**

| Option | What it would mean | Why / why not |
| --- | --- | --- |
| a. **force every candidate to 480 ms** | one column, directly comparable to the app | measures a model outside its receptive field; htdemucs would look worse than it is and the benchmark would answer the wrong question |
| **b. benchmark each model at its native segment, record `chunk_ms` per row** | the quality question ("how good can this model be on our set?") is answered honestly; the run config carries the chunk so a row is never ambiguous | chosen |
| c. benchmark both sizes | the real answer, but doubles the neural runtime for every candidate in a step that is already the expensive one | deferred to T4/T5, where the streaming design has to commit to a chunk |

**Decision:** the harness's `SeparatorPipeline` keeps `chunk_ms` explicit; the C0 DSP baseline runs
at 480 ms (its 3 s floor history makes it insensitive to chunking, and it *is* a shippable
candidate), and C1 htdemucs runs at `segment_s = 7.8`, recorded in its `SeparatorSpec.extra`. Every
report row states its chunk size, and **no quality comparison is made between rows with different
chunk sizes** without saying so.
**Consequence:** the benchmark measures the best each model can do, not the product's eventual
streaming behaviour. T4/T5 must re-measure the winner at the production chunk; if quality collapses
there, the answer is buffering with algorithmic latency (emit 7.8 s windows) rather than a smaller
chunk. Measured here: htdemucs RTF 0.45 / 1 574 MB peak RSS at 7.8 s segments on 4 vCPU.

## D-028: T3's outcome — mdx-extra is the quality reference, htdemucs is the implementation target, and neither may ship yet
**Status:** accepted (2026-12-08, delegated) — option (b), the two-track outcome. T3.7 is signed off; T4/T5/T6 may build on it.
**Context:** three candidates were benchmarked on the 12-clip subset and the winner was re-run on the
full set (50 clips, 21.4 min). The numbers are in `docs/reports/benchmark.md`; the licence verdicts
are in `docs/reports/model-licenses.md`.
**Measured (subset, D-027 chunking, faster-whisper `small`):**

| candidate | WER Δ en | WER Δ ar | music removed | speech dropouts | RTF | weights |
| --- | --- | --- | --- | --- | --- | --- |
| `dsp-baseline` | −0.33 | +0.43 | +0.23 dB | 0 | 0.011 | 0 MB |
| `htdemucs` | −0.21 | −11.61 | +60.27 dB | 30 | 0.547 | 84 MB |
| `mdx-extra` | −0.72 | −13.00 | +52.03 dB | 17 | 0.687 | 670 MB |

Full set, `mdx-extra` only: WER Δ −4.04 (en) / −6.89 (ar), +42.55 dB removed on music-only clips,
RTF 0.854. Categories that got *worse*: conversation +3.32 pt (two speakers in one channel, D-026).

**Options:**

| Option | What it would mean | Why / why not |
| --- | --- | --- |
| a. `mdx-extra` for everything | best clarity and fewest holes; 670 MB, RTF 0.69 | the quality bar, but 8× the weights and 25 % slower than C1 |
| **b. two-track: `mdx-extra` as the quality bar, `htdemucs` as what T4/T5 build against** | the product aims at the best measured clarity while the pipeline that has to fit a phone is the small one; the gap is explicit and re-measurable | chosen — the difference in clarity is under 0.5 pt on the worse language, while the size difference is 8× |
| c. `dsp-baseline` only | redistributable today | it removes 0.23 dB; it is not a separator |

**Decision:** adopt (b): `mdx-extra` is the quality reference every later stage compares against,
`htdemucs` is the model T4/T5 wires up and T6 measures on a device. Neither is shippable: both are
`research-only` (D-002 — now decided as "research now, licence pass before release"). The DSP
baseline stays in the harness as the calibration control and as the only redistributable fallback,
not as the product.
**Consequence:** T4 must re-measure `htdemucs` at the production chunk (D-027), and T5/T6 must report
the clarity gap between what ships (if anything does) and the quality bar. The dropout counts are not
proof of audible cuts — the detector also fires on music-only passages inside a speech clip — so a
listening pass is the next step before any "no cuts" claim, and that is T7's job.

**Signed off (2026-12-08, delegated: "choose what is best in terms of quality and future app
implementation") — option (b).** The rationale is a trade, not a preference: `mdx-extra` is ahead by
0.51 pt of WER on English and 1.39 pt on Arabic (subset), which is inside the Arabic recogniser's
own disagreement (D-025) — so the quality bar is real but the *clarity* difference is small, while the
size difference is 8× (670 MB vs 84 MB). A phone build has to fit a model in an APK and a RAM
budget; the bar is what keeps it honest on the days that is uncomfortable.

Commitments that follow from accepting it:
* T4 (4.10) measures the **product** chain with htdemucs at the shipped 480 ms chunk and reports it as
the section 4 numbers; mdx-extra is re-run only when a change has to be judged against the bar.
* T5 reports its quantised/exported model against **both** its own baseline and the mdx-extra bar, so
  "we optimised" can never mean "we compared against ourselves".
* T6 builds one APK against htdemucs only. The 670 MB checkpoint never enters the mobile path, and
  the app's claim is the htdemucs number, not the bar's.
* Neither model is shippable until D-002's pass is done; the APK this task produces is a research
  build (D-002, T6.8).

## D-029: The level match may boost by at most 6 dB, and §4 attenuation is measured on the shipped file
**Status:** adopted (2026-12-08, delegated) — closes the open question in `docs/tasks/T4-4.10-plan.md`
**Context:** the chain matches each file's loudness to *its input* so the isolated voice sounds as
loud as the recording did. On a `music-only` clip that correction restores exactly the level the
separator removed, so the §4 attenuation target and the loudness match pulled against each other.
The 4.10 plan offered two readings. Reading (1) was also a **product defect**, not only a reporting
question: a user who uploads a clip with no voice would get the music back at full level, because
the match lifted whatever residue the separator left.
**Options:**

| Option | What it would mean | Why / why not |
| --- | --- | --- |
| a. keep the ±24 dB match, report the shipped level | one number, no new rule | a 12 dB removal comes back at 0 dB; gentle/balanced presets would measure as if they removed nothing, and the app would amplify an emptied file |
| **b. cap the boost at 6 dB, report the shipped level, print the cap in the report** | the promise "you hear your voice at the level you recorded it" survives for real speech, and removal survives for everything else; the unseen part of the difference is bounded and stated | chosen |
| c. report only the separator's attenuation (`loudness_match=False`) | clean separation of concerns | never measures what a listener actually receives, and would need a second run per clip to pair with it |
| d. skip the match when the file is mostly silent | closest to "do the right thing" | a threshold on top of a threshold: an arbitrary cliff that a quiet recording can fall off; the cap is continuous and testable |

**Decision:**
* `voiceiso.loudness.match_loudness`/`match_gain_db` take `boost_limit_db`; cuts stay free up to 24 dB.
* The shipped chain (`SampleChain`, therefore `voiceiso run` **and** the harness) delivers with
  `max_boost_db = MAX_MATCH_BOOST_DB = 6.0` and records `applied_gain_db`.
* **§4 "music attenuation" is the shipped output's level drop on `music-only` clips.** The report
  prints the 6 dB cap next to the column, so a reader can bound the hidden part: the separator's own
  removal is at most 6 dB larger than the number shown.
* `loudness_match=False` stays as a diagnostic for the separator alone (a test asserts the two
  differ by exactly the cap), never as the §4 cell.

**Why 6 dB:** step 4.5 requires speech-only controls within ±1 LU, i.e. the real speech cases need a
correction near 0 dB (measured: typically < 1 LU on syllabic speech-like audio). A correction larger
than a few dB therefore does not describe "the voice came out quiet", it describes a file the
cleaning emptied — and it is the emptying we must not undo. 6 dB is large enough to cover a mix whose
music was loud relative to the voice, small enough that htdemucs's measured 60 dB removal still ships
as > 50 dB (targets: 20/30 dB), and small enough that the §4 gate cannot be passed by a level match
alone.
**Consequence:** T6.3's Kotlin port must implement the same rule (constant, direction, and the
`applied_gain_db` it implies), and any future change to the cap changes the §4 numbers, so it is a
versioned decision like D-005, not a tuning knob.

## D-030: Offline device verification runs on one phone, with emulator profiles as separate smoke checks
**Status:** adopted (2026-12-08; you have one phone and no second device in scope)
**Context:** the work statement's T6 acceptance says "works offline in airplane mode on 3 reference
devices". Three physical devices are not available, and inventing them is not an option (D-007).
**Decision:** T6 verifies in three labelled tiers and never merges their evidence:
1. **Your phone, offline (airplane mode)** — the full checklist: install, pick, process, A/B, save,
   no network, RTF/memory/thermal observations. Only this row may read "offline device test passed".
2. **Two AVD profiles on your own computer** (API 26 low-RAM and API 34) — smoke checks: installs,
   launches, processes a bundled clip, UI not clipped, no crash. Reported as *emulator, not a device*;
   an emulator cannot support an RTF, memory or battery claim.
3. **Additional physical devices** — deferred. `docs/reports/device-test.md` states "1 of 3 physical
   devices" with the tier-2 rows marked as emulator smoke tests, so the report never implies three.
**Why:** the acceptance criterion exists to catch per-device variation (API level, codec support, RAM),
and a tiered record distinguishes what was actually seen from what was inferred. One honest row plus
two labelled emulators is stronger evidence than three rows that were not run, and it can be extended
to three real devices later without changing the document's structure.

## D-031: The §4 attenuation target is unreachable at Balanced as the preset is versioned
**Status:** proposed — needs a decision before the preset table is touched
**Evidence** (`docs/reports/phase1-quality.md`, htdemucs, whole 50-clip set, native 7.8 s window):
music-only attenuation **gentle 6.8 dB, balanced 15.6 dB, strict 82.1 dB**; WER Δ −3.44 / −4.05 /
−4.47 pt; speech change −0.1 / −0.1 / −0.2 dB.
**Cause, and it is arithmetic rather than a model failing:** `blend` mixes the stem back over the
original, so on a music-only clip the untouched share `1 − blend` survives and caps the level drop at
`−20·log10(1 − blend)` — 9.1 dB at 0.65, **16.5 dB at 0.85**, unbounded at 1.0. Balanced cannot reach
20 dB with a 0.85 blend, whatever the separator does; the report now prints that ceiling beside the
miss.
**Options:**

| Option | What it would mean | Why / why not |
| --- | --- | --- |
| **a. raise Balanced's blend to ~0.95 (26 dB ceiling) and re-measure that row** | the 20 dB target becomes reachable, the preset keeps a small safety margin of original audio | the measured clarity cost of *removing* that margin was negative (strict, blend 1.0, has the best WER), so this is the smallest change that meets the stated target; one preset re-run (~50 min here) confirms it |
| b. keep 0.85 and say §4 attenuation is met by Strict only | no preset retune, an honest miss | leaves a stated acceptance target unmet in the delivered preset table, which is what the work statement asked to meet |
| c. lower the §4 target to what Balanced achieves | the table matches reality | rewrites the requirement rather than meeting it — the one move D-026 rejected for the eval set |

**Recommendation:** (a), with (b) as the fallback if the re-measured Balanced row loses clarity or the
listening pass hears cuts. Until it is decided, the preset table stays at `PRESET_VERSION = 1` and the
report's "missed" line is the record — no preset was retuned to make a table green.
