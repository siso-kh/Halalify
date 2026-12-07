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

- [x] 3.0 **ASR backend comparison** (D-025 follow-up): faster-whisper `small`, whisper.cpp `base`,
      Vosk `en`/`ar` on the 12-clip subset. Report WER per backend per language, RTF, model size,
      licence — and state which backend the benchmark's WER column uses.
      check: `docs/reports/asr-backends.md` with a table and a recommendation per language.

      **Sub-steps (planned before code)**

      - [x] 3.0.1 Toolchain + weights: no `cmake` on this host, so install the `cmake` wheel, then
            build `pywhispercpp`; `vosk` from a wheel; fetch `ggml-base.bin` (whisper.cpp) and the
            Vosk en/ar models into `eval/models/`. Record sizes, sha256 and licences.
            check: each backend answers "what size am I" and imports cleanly.
      - [x] 3.0.2 `eval/asr_backends.py`: one `AsrBackend` protocol (`id`, `languages`, `size_bytes`,
            `licence`, `transcribe(samples, sr, language) -> text`) with three adapters —
            faster-whisper (existing `Transcriber`), whisper.cpp (CLI subprocess, 16 kHz WAV in,
            text out), Vosk (per-language `Model`/`KaldiRecognizer`). Registry raises a clear error
            for an unknown or unavailable backend instead of silently skipping it.
            check: `pytest tests/eval/test_asr_backends.py` with a fake backend; unknown name → error.
      - [x] 3.0.3 `eval/asr_benchmark.py`: transcribes the selected clips, scores WER against the
            reference with the existing `word_error_rate`, measures RTF and peak RSS (one backend
            per process, so RSS is not shared), writes `eval/results/asr/<backend>.json`.
            check: fake backend over synthetic clips → known WER; a clip without a transcript is
            reported as unscored, never as 0.
      - [x] 3.0.4 Report: `--report` merges every backend JSON into `docs/reports/asr-backends.md`
            — WER per language and per category, RTF, size, licence verdict, and a recommendation
            for "clean speech", "phone-band" and "music under talk".
            check: report is deterministic for the same inputs; missing backend is listed as
            *not run* with its reason.
      - [x] 3.0.5 Real run: three backends over the 9 speech clips of the subset, detached to a log
            (whisper.cpp `base` is the slow one). Any backend that cannot run is reported with the
            exact error, not dropped.
            check: `docs/reports/asr-backends.md` contains measured rows for every backend that ran.
      - [x] 3.0.6 Record the outcome in `DECISIONS.md` (D-025 follow-up result) and state in the
            report which backend the T3 benchmark's WER column will use.
            check: numbers traceable to `eval/results/asr/<backend>.json`.
- [x] 3.0b **Attribute the two hard clips** (follow-up asked for after 3.0): `conv-en-01` and
      `inst-ar-01` score 47–97 % on every backend. Rebuild them from their stems and score each
      part, so the number is attributed to the mix instead of blamed on the reference.
      check: `docs/reports/hard-clips-diagnosis.md`, and every caveat rendered in
      `docs/reports/asr-backends.md` is derived from the clip's recipe, not a hand-written list.
- [x] 3.1 `Separator` interface finalised (`chunk → chunk`, stateful-safe, streaming-friendly)
      plus `models/registry.py` (name → loader, license metadata, weights hash).
      check: `pytest tests/unit/test_registry.py`; unknown model → clear error.
- [x] 3.2 Implement C0 DSP baseline + tests with known synthetic mixes.
      check: attenuation measured on synthetic mix ≈ designed value; speech-only control ≈ 0 dB gain change.
- [x] 3.3 Implement C1 wrapper (chunked, weights read from disk, segment size tuned to the host's RAM).
      check: 30 s clip processes end-to-end; `tests/slow/test_demucs.py`.
- [x] 3.4 Add C2/C3/C4 wrappers, one per commit, skipping gracefully if weights cannot load.
      check: each wrapper has a smoke test on a 10 s clip.
      **status:** C2 (open-unmix) is unreachable here (Zenodo IPv6-only, no v6 route). C4 landed as
      the **unquantized MDX bag** (`mdx_extra`), which needed multi-file weights in the registry;
      `tests/slow/test_mdx.py` is its 10 s smoke test. The quantized `mdx_extra_q` stays excluded
      (`diffq` will not build on Python 3.12).
- [x] 3.5 License audit file `docs/reports/model-licenses.md` with exact quotes and links.
      check: every shipped/compared model row has a license verdict: `redistributable`,
      `research-only`, or `unknown` — no blanks.
- [x] 3.6 Run the benchmark on the 12-clip subset and generate `docs/reports/benchmark.md`
      including a recommendation and the trade-off discussion (voice quality first).
      check: numbers traceable to `eval/results/models/<candidate>/results.json` (gitignored).
      **Note:** the winner's full-set run is not part of this pass; it is listed as still owed in
      the report and belongs with the 3.7 sign-off.
- [x] 3.7 Decision recorded in `DECISIONS.md` (chosen model, why, what would change the choice),
      then escalate to you for sign-off before T4 pins it.
      **status:** D-028 is written and **proposed, not accepted** — it names `mdx-extra` as the
      quality reference and `htdemucs` as the implementation target, and says plainly that neither
      may ship. T4 must not build on it until the user signs off.

## Evidence (filled while executing)

**3.0 — ASR backend comparison**

Toolchain (3.0.1): no system `cmake`, so the wheel was used (`cmake 4.5.1`), then
`pywhispercpp 1.5.1` built against it; `vosk` from a wheel. Weights into `eval/models/`
(gitignored): `ggml-base.bin` 141 MiB, Vosk `small-en-us` 68 MB, Vosk `ar-mgb2` 666 MB,
faster-whisper `small` cache 927 MB.

Tests (3.0.2–3.0.4): `pytest tests/eval/test_asr_backends.py` → **14 passed** (pooled WER by
words, unscored clips, backend failure reasons, missing-weights errors, registry names,
report determinism, "not run" rows).

Run (3.0.5):

```
python -m eval.asr_benchmark --all      # one process per backend, 3/3 ran
python -m eval.asr_benchmark --report   # docs/reports/asr-backends.md
→ 9/12 clips scored per backend (the 3 beds/silence have no transcript)
→ faster-whisper small  en 16.33 %  ar 33.33 %  all 20.57 %  RTF 0.141  1625 MB
→ whisper-cpp base      en 19.60 %  ar 53.03 %  all 27.92 %  RTF 0.067   722 MB
→ vosk                  en 28.14 %  ar 41.67 %  all 31.51 %  RTF 0.093  1034 MB
```

Findings recorded in D-025: faster-whisper `small` wins every category, so it stays the
measuring instrument; whisper.cpp `base` is 2x faster and 6.5x smaller but loses 20 points of
Arabic, so it is the mobile-path candidate, not the yardstick. Arabic absolute WER spans 20 points
between backends, which is why WER is reported per language and never pooled into one headline.

Host noted on 2026-12-06: 4 vCPU / 8 GB (the earlier 2 vCPU / 4 GB in `docs/ENVIRONMENT.md` no
longer holds; that file is updated).

**3.0b — why `conv-en-01` and `inst-ar-01` score 47–97 %**

Built `eval/asr_diagnose.py`: it rebuilds a clip from the stems the generator used (same
`eval.mix` functions), scores each stem against **its own** transcript, then the collage without
the bed, then a bed sweep — and writes `docs/reports/hard-clips-diagnosis.md`. Tests:
`tests/eval/test_asr_diagnose.py` → 8 passed (own-transcript rule, dataset overlap reproduced,
requested level kept, report deterministic).

```
conv-en-01  source A alone 4.88 % · source B alone 9.30 %   (references match their audio)
            both voices, no bed 48.00 % · +10 dB 49.60 % · 0 dB 44.80 % · −5 dB 40.00 %
inst-ar-01  speech alone 14.71 % · +10 dB 23.53 % · 0 dB 70.59 % · −5 dB 120.59 %
```

So neither clip is a harness bug: `conv-en-01` is two speakers summed in one channel (the bed adds
nothing on top — the overlap already costs ~48 %), and `inst-ar-01` is a pluck-oud bed at 0 dB SNR,
where the same recogniser goes 14.7 % → 70.6 % purely as the bed approaches the speech level.

The benchmark now records a `caveats` list per clip **derived from the recipe**
(`overlap: true`, `snr_db <= 0`) and renders an "absolute WER that belongs to the clip" section;
tests in `tests/eval/test_asr_caveats.py` → 6 passed. Recorded as D-026.

**3.1 — separator contract and registry**

`voiceiso/models/base.py` (protocol + `run_stream`), `voiceiso/models/registry.py` (row per
candidate: builder, weights URL/sha256/size, licence verdict), `eval/model_pipeline.py` (chunked
adapter). The length rule is enforced, not trusted: a separator that changes its length, returns
non-finite samples, takes stereo, integer samples or the wrong rate gets a `SeparatorError` naming
the numbers. A candidate that cannot be built raises `ModelUnavailable` with the recorded reason
(`htdemucs` → "wrapper and weights land in T3 step 3.3") instead of disappearing.
check: `pytest tests/unit/test_separator.py tests/unit/test_registry.py` → 20 passed.

**3.2 — C0 DSP baseline**

`voiceiso/models/dsp.py`: STFT gate whose floor is the 10th percentile of the last 3 s per bin
(minimum statistics), so a stationary bed is attenuated and a transient one is not. Measured on
synthetic mixes (6 s, 48 kHz): speech-only speech band −0.01 dB; steady 200 Hz note −19.9 dB;
speech + note → note −16.8 dB, speech band +0.4 dB. Chunk size changes the floor estimate
(15.4 dB at 240 ms vs 19.1 dB at 960 ms) but not the speech band, which is pinned by the test.
check: `pytest tests/unit/test_dsp.py` → 11 passed. Not yet scored on the eval set — that is 3.6.

**3.3 — C1 htdemucs wrapper**

`voiceiso/models/htdemucs.py`: reads the released checkpoint directly (`klass` + `kwargs` + `state`,
never Demucs' downloader), feeds the mono chunk to both channels of the stereo model, keeps the
`vocals` stem, averages the channels back to mono, resamples 48 kHz ↔ 44.1 kHz with torchaudio and
forces the output to the input length, so a chunk boundary never shifts the timeline. Torch is
imported inside the methods: the registry, the harness and the DSP baseline stay importable on a
machine without torch, and a missing stack is a `SeparatorError` naming the install command.

Registry: `htdemucs` now has a builder, `weights_sha256 8726e21a…faa8b4` and
`weights_bytes 84 141 911`; `available` now means *buildable here* (builder **and** weights
present), and `blocked_reason()` gives a report row its "not run because …" text.

Measured on this host (torch 2.15.0+cpu, demucs 4.1.0, 4 vCPU): model load **1.90 s**, a 30 s
48 kHz clip separated in **13.59 s → RTF 0.45**, **peak RSS 1 574 MB**. Weights are gitignored and
re-fetched per workspace (`models/955717e8-8726e21a.th`, `VOICEISO_MODELS_DIR` override).

Chunk size is the finding worth carrying forward: the wrapper honours the 480 ms contract chunk,
but htdemucs was trained on 7.8 s segments, so the benchmark runs it at `segment_s = 7.8` and
records that in the run config. DSP stays at 480 ms. **D-027** records why the two rows are not
comparable across chunk sizes.

check: `pytest -q -m slow tests/slow/test_demucs.py` → **5 passed** (30 s end-to-end, determinism,
480 ms chunk, 16 kHz phone-band round trip, weights hash); `pytest tests/unit/test_htdemucs.py` →
6 passed; full suite (slow excluded by default now) **342 passed**.

**3.4 — optional candidates: two attempts, both blocked by this host (recorded, not skipped)**

* **C2 open-unmix `umxhq` vocals.** The official checkpoint is on Zenodo
  (`zenodo.org/records/3370489/files/vocals-b62c91ce.pth`), and `zenodo.org` resolves to **IPv6 only**
  in this workspace (`2001:1458:…`) while the host has no IPv6 route: every fetch returned HTTP 504
  or no connection at all (`curl -4` and `-6` both fail; `huggingface.co` and
  `dl.fbaipublicfiles.com` answer 200). The package itself installs (`openunmix 1.3.0`). C2 is
  therefore **not run: weights unreachable**, and no mirror is substituted for the DOI-hosted file
  because an unverified copy is not the model the licence audit talks about (D-002).
* **C4 MDX-Net (`mdx_extra_q`, quantized).** The bag is on the reachable
  `dl.fbaipublicfiles.com` host, but its checkpoints load only through `diffq`, and `diffq` fails to
  build a wheel on Python 3.12 here (`ERROR: Failed building wheel for diffq`). The unquantized
  `mdx_extra` bag is the fallback; both are 4-checkpoint bags, so the registry needs multi-file
  weights before either can be registered (`verify_weights` hashes one file per candidate today).

Next for 3.4: either wait for an IPv4 route to Zenodo, or add multi-file weights to the registry
and take `mdx_extra` (no `diffq`) as the third candidate. Neither is a code defect; both are
environment constraints, and the benchmark report will say which candidates were runnable here.

**3.4 — C4 MDX-Net bag (`mdx_extra`) and multi-file weights**

`weights_extra` was added to `ModelEntry`: a candidate can now need several files, each with its own
URL, sha256 and size. `available` means *every* file is present, `blocked_reason()` names the first
one missing with its fetch URL, and `verify_weights` hashes all of them — a bag whose second member
came from somewhere else is a different model, and the report must not imply otherwise.
`describe()` lists every file with a `present` flag.

`voiceiso/models/mdx.py` builds `BagOfModels` from the four checkpoints (670 MB total) and shares
the inference path with C1 through `htdemucs.vocals_from_model`, so the two candidates cannot drift
apart in resampling, channel handling or length fitting. Weights are on the reachable
`dl.fbaipublicfiles.com`, hashed in the registry; the quantized variant is still excluded.

check: `pytest tests/unit/test_mdx.py tests/unit/test_registry.py` → 15 passed (four-file bag,
partial bag refused, missing member named with its URL, every file hashed);
`pytest -m slow tests/slow/test_mdx.py` → 2 passed (hashes + 10 s end-to-end);
measured: load 7.0 s, RTF 0.79, peak RSS 2 280 MB for a 24 s clip with C1 also loaded.

**A bug the benchmark found in C0 (fixed here).** The DSP baseline amplified the first samples of
every chunk: with a single analysis window, dividing the overlap-add by the window sum multiplied the
near-zero window edge by ~100. On real music clips the output peaked at **118** (input 0.71). Fixed by
pre-padding each chunk by `window - hop` so every sample is fully overlapped; the music-only level
change went from **+5.55 dB** to **-0.23 dB** and the peak to 0.69. Regression test:
`test_a_chunked_pass_never_amplifies_the_signal`. The 3.2 evidence above was measured before this
fix and is superseded by the numbers in `docs/reports/benchmark.md`.

**3.5 — licence audit**

`docs/reports/model-licenses.md` audits code and weights separately, quotes the rights holders and
links each quote: the Demucs maintainer on issue #327 ("the model weights are not covered by the MIT
license, and are provided only for scientific purposes"), the same author's README declining to grant
a weight licence, the MUSDB18-HQ Zenodo terms ("educational purposes only … should not be used for any
commercial purpose"), and the Open-Unmix README (umxl explicitly CC BY-NC-SA 4.0, umxhq trained on
MUSDB18-HQ). Verdicts: C0 `redistributable`; C1 and C4 `research-only`; C2 `research-only` and not
measured (host unreachable); C3/C5 `unknown`, never fetched.

The audit is prose a human reviews, so a test keeps it honest: `tests/unit/test_licenses_doc.py`
checks that every registry candidate has a row carrying its registered verdict, that the two key
quotes are present, that D-002 is referenced, and that every evidence link is https.

**What it changes:** the benchmark is legitimate research use, but **no neural candidate may ship
yet** — so T4/T5 must not assume the winner is distributable, and the D-002 options (permission,
permissive-data fine-tune, DSP-only, or on-device separation off) stay with the user.

**3.6 — benchmark on the subset**

`eval/model_benchmark.py`: runs every registered candidate through the T2 harness on the same 12
clips (`SUBSET` fixed in code), records the chunk per candidate (D-027), the run's peak RSS and the
registry description, then merges the per-candidate `results.json` files into
`docs/reports/benchmark.md`. The report is generated, never hand-edited.

```
candidate     chunk   WER Δ en  WER Δ ar  music removed  speech dropouts  RTF    weights
dsp-baseline   480 ms   -0.33     +0.43       +0.23 dB          0         0.011    0 MB
htdemucs      7800 ms   -0.21    -11.61      +60.27 dB         30         0.547   84 MB
mdx-extra     7800 ms   -0.72    -13.00      +52.03 dB         17         0.687  670 MB
```

Ranking rule, fixed before the numbers were read: eligible only if it removes ≥ 6 dB on music-only
clips; then the **worse** of the two language WER deltas, speech-clip dropouts, discontinuities,
attenuation, RTF. `dsp-baseline` is therefore ineligible (0.23 dB removed) whatever its WER; between
the two neural models `mdx-extra` wins on clarity and on holes while `htdemucs` removes more music,
runs 20 % faster, and is **8× smaller**.

Two measurement choices are stated in the report rather than hidden: dropouts are counted on
speech-bearing clips only (a hole on a music-only clip is the removal itself), and peak RSS includes
the resident faster-whisper backend (~1.6 GB), so the RSS column compares candidates, it is not a
model-size measurement.

check: `pytest tests/eval/test_model_benchmark.py` → 5 passed (music-only dropouts excluded, ranking
uses the worse language, a do-nothing candidate ranks last, deterministic render, no invented
candidate); full run `python -m eval.model_benchmark` → 12/12 clips per candidate, report written.

**3.6 second half — the winner on the full set**

`python -m eval.model_benchmark --candidates mdx-extra --full` re-ran the winner on all 50 clips
(21.4 min of audio, 0 from cache) and the report grew a "Full set" section, generated the same way:

```
mdx-extra  50 clips  WER Δ en -4.04   WER Δ ar -6.89   music removed +42.55 dB   speech dropouts 219   RTF 0.854
```

Per category: lecture-music −11.13 pt, spoken-instruments −24.67 pt, news-bed −0.16 pt, phone-noisy
−0.28 pt, speech-only +0.25 pt, **conversation +3.32 pt** (the two-speaker clip, D-026: no separator
is expected to fix it). Dropouts are high on music-bed categories, but the detector counts any voiced
input frame whose output dropped 30 dB, so music-only passages inside a lecture count too; the report
now says this next to the number instead of leaving it to be inferred.

`htdemucs` was **not** re-run on the full set: the plan asks for the winner's full pass, and one
candidate keeps the run inside a shell budget. If the choice is contested, that is the next run.


## Exits
A chosen model, a documented license verdict, and a measurable reason — or a clear
statement that the desktop targets are not reachable with any candidate tested.
