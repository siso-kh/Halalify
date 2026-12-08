# T4 — Reference pipeline (the product engine)

**Branch:** `feat/T4-reference-pipeline` · **Depends on:** T3 · **Gate:** F1–F7 satisfied by tests; section 4 measured

Acceptance: full pipeline (work statement §5) as a CLI with the 3 sensitivity levels;
meets §4 targets on desktop for ≥ 90 % of clips.

## Pipeline contract

```
probe → validate → decode (streaming, ffmpeg) → resample
      → chunk (10 s / 1 s overlap, sample-exact)
      → separate (model, per sensitivity preset)
      → post-process (residual-music gate w/ smooth fades, high-pass, de-ess-free)
      → stitch (COLA cross-fade) → loudness match to input → encode (+ remux for video)
```

* Output sample count equals input sample count (no trim, no pad beyond codec framing).
* Cancellation: cooperative token checked between chunks; partial temp files removed;
  exit code 130; no half-written output ever appears at the destination.
* Atomic output: write `*.part` then rename.
* Progress: `--progress json` (one JSON object per chunk) and human progress bar.
* Sensitivity presets are a versioned table (D-005): `{blend, gate_threshold, min_gain,
  post_filter, music_only_attenuation_target}` for gentle/balanced/strict.

## Mini-steps

- [x] 4.1 `AudioInfo` + decode path: video (mp4/webm) and audio (mp3/wav/m4a), mono/stereo,
      16–48 kHz, 8 kHz phone recordings accepted via resample.
      check: `pytest tests/unit/test_decode.py` (format matrix), memory stays flat on a 10-min file.
      done: `voiceiso/audio/decode.py` (`iter_decoded` streaming, 1 s blocks, ffmpeg does
      downmix + resample). `pytest tests/unit/test_decode.py` → 14 passed in 4.52 s, including
      wav/mp3/m4a/mp4/webm/8 kHz matrix and the 10-min peak-RSS bound (< 40 MB growth).
- [x] 4.2 Chunker + stitcher, sample-exact.
      check: `pytest tests/unit/test_chunker.py` — reconstructed passthrough equals input
      exactly (0-sample diff) for odd lengths; cross-fade sums to unity.
      done: `voiceiso/audio/chunker.py` (`ChunkGrid` 10 s / 1 s overlap, `Stitcher` written as
      `out += (new - out) * t` so a passthrough is bit-exact, not merely close; gaps and partial
      finishes raise `ChunkError`). `pytest tests/unit/test_chunker.py` → 23 passed, including
      `array_equal` passthrough at 35 s + 7 samples and 28 s + 1 sample, unity on constant audio.
- [x] 4.3 Separator invocation per preset; blend between original and isolated voice.
      check: `tests/pipeline/test_pipeline_fake.py` with FakeSeparator (identity, silence,
      attenuate-by-6 dB) asserting expected gains.
      done: `voiceiso/presets.py` (the D-005 table, `PRESET_VERSION = 1`: blend 0.65/0.85/1.0,
      gate −25/−35/−45 dBFS, floor −6/−12/−24 dB, targets 12/20/30 dB) and `voiceiso/pipeline.py`
      (`SeparationStage` runs the model at 480 ms, then `blend()` = `original + (stem − original)·b`).
      `pytest tests/pipeline` → 27 passed; full suite **418 passed, 3 skipped**.
      Gains checked arithmetically: identity is bit-identical at every level, deletion gives
      `1 − blend` (−9.1 / −16.5 / −∞ dB), a 6 dB separator gives `1 + b(g − 1)`.
- [x] 4.4 Post-processing: residual-music gate with smooth fades (no hard cuts), gain floor,
      optional high-pass; silence passthrough.
      check: gate never produces a > X dB step within 5 ms; silence stays silent (no noise floor boost).
      done: `voiceiso/postprocess.py` — downward expander on a 20 ms window / 5 ms hop, closed
      toward `min_gain` with 8 ms close / 40 ms open smoothing and a **0.2 dB/ms rate cap**, so no
      5 ms window can move more than 1 dB (task bound: 3). High-pass is a zero-phase 2nd-order
      Butterworth in the frequency domain (no scipy in the engine). Silence is short-circuited and
      returned `array_equal`, so no stage can add a floor. `pytest tests/unit/test_postprocess.py`
      → 24 passed; full suite **442 passed, 3 skipped**.
- [x] 4.5 Loudness match: integrated LUFS of output within ±1 LU of input (speech-only controls).
      check: `test_loudness.py` on synthetic speech-like signal.
      done: `voiceiso/loudness.py` — real BS.1770-4: K-weighting (published 48 kHz coefficients,
      bilinear design at other rates), 400 ms blocks / 100 ms hop, absolute −70 LUFS and relative
      −10 LU gates, −0.691 offset. `match_loudness()` applies the measured difference with a
      ±24 dB sanity bound and an optional peak ceiling; silence is left untouched.
      `pytest tests/unit/test_loudness.py` → 22 passed, including −3.0 LUFS for a full-scale
      1 kHz sine, scale invariance, gaps not counted, and speech-like clips at ±12/−6/+3/+6 dB
      all landing within 1 LU (typically < 0.1).
- [x] 4.6 Encode: WAV (default, same sample rate) + MP3 (lameenc), correct metadata.
      check: ffprobe duration matches within one codec frame; bit depth/rate reported.
      done: `voiceiso/output.py` — `encode(samples, rate, dest)` dispatches on the suffix, writes
      `<dest>.part` and `os.replace`s it into place (auto-removed on failure). WAV is sample-exact
      at the input rate, 16-bit by default and 24-bit on request; MP3 is 128 kbps CBR mono via
      `lameenc` (now a runtime dep). `inspect_output()` reads a written file back with ffprobe.
      MP3 framing measured: silence pads the final 1152-sample frame and LAME prepends one
      encoder-delay frame, so 1.000 s at 48 kHz reports **1.032 s** — i.e. within two frames
      (48 ms), one frame of content padding plus one delay frame; no audio is trimmed or
      resampled. `pytest tests/unit/test_output.py` → 18 passed (WAV 16/24-bit, 8 kHz rate kept,
      sample-exact frame count, MP3 rate/bit-rate/duration at 0.5/1.0/2.7/3.0 s, 96 kHz MP3
      refused, clip-not-wrap, atomic `.part` cleanup).
- [x] 4.7 Video path: extract → process → remux with original video stream copy; audio offset 0.
      check: `test_video.py` — output has video stream byte-identical, audio duration matches.
      done: `voiceiso/video.py` — `remux()` maps `0:v:0` with `-c:v copy` and `1:a:0` from the
      processed stream, picks AAC (mp4/m4v/mov) or Opus (webm) for the destination container and
      names the muxer explicitly because `<dest>.part` carries no extension. No `-itsoffset` and
      no `-copyts` (audio starts at 0, asserted from ffprobe `start_time`), no `-shortest` (the
      audio is never trimmed to the picture), `-map_metadata 0` keeps rotation/dates.
      `remux_samples()` spools in-memory audio to a temporary WAV beside the destination and
      removes it whatever happens. `pytest tests/unit/test_video.py` → 8 passed: every video
      packet's MD5 is identical between input and output (mp4 and webm), output audio duration is
      within one AAC frame of the processed stream (1.0217 s vs 1.022 s at 48 kHz), the original
      sound is provably replaced (silence in → silence out, picture still moving), a muted video
      gains a track, and an audio-only source / non-video destination / corrupt track are refused
      with no `.part` or destination left behind.
- [x] 4.8 Cancellation + progress.
      check: cancel at 40 % → no destination file, temp cleaned, exit 130; progress JSON parses.
      done: `voiceiso/cancel.py` (`CancelToken.check()` between chunks, `Cancelled` = exit 130,
      `sigint_cancels` turns the first Ctrl-C into a token cancellation and the second into
      `KeyboardInterrupt`), `voiceiso/progress.py` (JSONL on stderr, one object per chunk plus a
      final `done`, percentages from audio processed so they never run backwards), `StreamChunker`
      in `voiceiso/audio/chunker.py` (the 10 s / 1 s grid for audio that is still arriving; spans
      and stitched audio identical to `ChunkGrid`, tested at four lengths), `Stitcher.finish(pad=True)`
      for a decoder shortfall, and `voiceiso/run.py` (`run_file`: probe → streaming decode → chunk →
      separate + blend → post-process → stitch → whole-file loudness → encode/remux; nothing is
      written, not even `<dest>.part`, until the last step). The token is polled between file
      chunks and between the model's own 480 ms chunks. CLI `run` (`-o`, `-s`, `--model`,
      `--progress human|json`, `--overwrite`) is wired here; 4.9 still owns `--json` and `compare`.
      `pytest tests/pipeline/test_run_cancel.py` → 10 passed: a token cancelled from inside the
      separator once it has seen 40 % of a 35 s call exits **130**, leaves **no destination, no
      `.part`, and only the input file** in the directory, reports the token's reason on stderr
      (no traceback) and still prints the chunk events that completed; an up-front cancel writes
      nothing; JSON progress parses line by line into chunk events then `done`; the output sample
      count is exactly the promised 48 000 for a 1 s input; an existing destination is refused
      without `--overwrite`. Full suite **501 passed, 3 skipped**.
- [x] 4.9 CLI UX: `voiceiso run in.mp4 -o out.wav -s balanced`, `--overwrite`, `--json`.
      check: `test_cli_run.py` golden-path + error paths (F7 messages).
      done: `run --json` prints one summary document on stdout (input, output, preset +
      `preset_version`, model id, sample rate/count, chunks, duration, and ffprobe's read-back of
      what was written) while progress stays on stderr, so `run ... --json | jq` is clean.
      `voiceiso/compare.py` adds `voiceiso compare original cleaned`: both sides' duration, rate,
      channels and integrated LUFS, the level and length deltas, and with `-o` an alternating A/B
      file — B matched to A's loudness, both cut from the same offsets, stopping at the shorter
      file, written through the normal atomic encoder; `--segment` and `--json` included. Model
      failures are now user-facing messages: an unknown `--model` exits 2, a known-but-unavailable
      candidate exits 5 with the recorded reason.
      `pytest tests/unit/test_cli_run.py tests/unit/test_compare.py` → 20 passed: golden paths for
      both commands (JSON parsed, progress kept off stdout), A/B alternation and level matching
      checked from the written file, and the F7 matrix — missing input 4, unsupported extension 2,
      corrupt input 3, unknown preset 2 listing the levels, existing destination 2 with the file
      untouched, video destination from an audio input 2, unsupported output 2, unknown model 2,
      missing compare input 4; every message starts with `error:` and carries no traceback.
      The CLI's video path is also covered end to end (`voiceiso run clip.mp4 -o out.mp4`): every
      video packet's MD5 is identical to the input's, `nb_frames` and codec match, the AAC track
      starts at 0 and its duration is within one frame of the input's.
      Full suite **521 passed, 3 skipped**.
- [x] 4.10 Full-harness evaluation in all three levels; write `docs/reports/phase1-quality.md`.
      check: §4 table filled with real harness numbers; any miss reported as achieved value + cause.
      plan: `docs/tasks/T4-4.10-plan.md` — blocked on the separator weights (`models/`), the eval
      audio (`eval/data`, built by `python -m eval.make_dataset`) and the ASR runtime
      (`faster-whisper`); the phone RTF/memory targets stay unmeasured here (T5 owns them).
      scaffold: the chain itself lives in `voiceiso/chain.py` (`SampleChain`: 10 s / 1 s file
      chunks → 480 ms separator → blend → post-process → stitch → whole-file loudness match) and
      is the one `voiceiso run` drives, so the harness cannot score a copy of it.
      `eval/product_pipeline.py` puts that chain at one preset behind the harness `Pipeline`,
      selectable with `--pipeline product --preset …` in `eval/harness.py`; `eval/phase1_quality.py`
      checks availability, runs the three presets and renders the §4 report. The report's provenance
      line now states how many harness runs produced it, and `--check` (which runs none) says so
      instead of claiming three. `docs/reports/phase1-quality.md` is generated by
      `python -m eval.phase1_quality --check --report …` and names every missing input instead of
      printing a zero. `pytest tests/eval/test_phase1_quality.py` → 8 passed with deterministic
      separators: three presets run, attenuation follows the blend (≈5.8 / 8.8 / 12.4 dB), a miss
      renders as `missed (…)`, WER/device cells say `not measured`, the report is byte-stable
      across two renders,       the scaffold does not claim runs it never made, and `ProductPipeline.run`
      agrees with `run_file` to 16-bit quantisation on the same clip. The plan's open decision is
      settled as **D-029** (2026-12-08): the delivery's level match may boost at most 6 dB
      (`MAX_MATCH_BOOST_DB`, `SampleChain.applied_gain_db` records what was applied), and 4.10
      reports the **shipped file's** attenuation with that cap printed beside the column, so the
      separator's own removal is bounded to at most 6 dB more.

      **Measured (2026-12-08)** — `eval/data` built here (50 clips, 21.4 min, every category full),
      faster-whisper `small` int8 installed, three presets over the whole set with WER on 40 clips each
      (`python -m eval.phase1_quality --chunk-ms 7800 --report docs/reports/phase1-quality.md`):

      | target | gentle | balanced | strict | verdict |
      | --- | --- | --- | --- | --- |
      | WER Δ (≤ 3 pt) | −3.44 pt | −4.05 pt | −4.47 pt | met (music removed, less of it misheard) |
      | music attenuation (bal ≥ 20, strict ≥ 30 dB) | 6.8 dB | **15.6 dB** | 82.1 dB | balanced missed |
      | speech change (~0 dB) | −0.1 dB | −0.1 dB | −0.2 dB | no measurable speech loss |
      | desktop RTF | 1.25 | 1.25 | 1.25 | 4-core VM, native 7.8 s window |
      | length mismatches | 0 | 0 | 0 | timeline preserved at every level |

      Causes, measured rather than argued: balanced's 15.6 dB is arithmetic, not a model failure —
      blend 0.85 leaves 15 % of the original bed, a 16.5 dB ceiling now printed in the report, while
      strict (blend 1.0) has no ceiling and lands at 82.1 dB. The preset table's own promise
      (12/20/30 dB) is inconsistent with its blends; that is D-031. Dropouts 0 / 129 / 497 are the
      detector's count, which also fires on music-only passages (D-028), so they are not a "cuts"
      finding and the listening pass is still unrun.

      **Cost finding that changes the product path:** at the shipped 480 ms model chunk htdemucs pads
      every call to its 7.8 s transformer segment — measured ~7.7× realtime, i.e. ~4.5 min per 20 s
      clip, ~3 h per preset — so the pre-measurement default was unusable and the 480 ms numbers could
      not be produced for the full set. The harness now takes `--chunk-ms` and `voiceiso run` exposes
      it too, so the buffered configuration the app needs (D-027: emit 7.8 s windows) is reachable and
      is what this table measures (≈1.25× realtime). The report states the non-default chunk in prose.

      Two harness defects found by running it: `--resume` read the per-clip cache only *after* scoring
      the clip, so an interrupted run repeated all its work and threw the result away (it is now
      checked before the pipeline runs, with a test that asserts zero pipeline calls on a resume); and
      the three presets each paid for the same separation, now shared through an exact per-chunk stem
      cache whose replay is labelled instead of being reported as a fast RTF. Peak RSS of the run
      process was 2369.8 MB (desktop, informational); the stored results predate memory recording, so
      the report says `not measured` there rather than borrowing the renderer's 81 MB.

      Full suite **535 passed, 1 skipped, 7 deselected**.

## Notes
`voiceiso probe`, `run`, `compare` (A/B two files for your listening) are the whole CLI.
No shipped GUI on desktop — the app is the UI. `webapp/` is a manual-test front-end only (below).

## Deviation — manual-test web app (2026-12-08)

Asked for during 4.10: a browser page that takes an audio/video file and returns the music-free
version, so the pipeline can be exercised by hand while the measurements are blocked.

* **Scope.** `webapp/server.py` (stdlib HTTP server) + `webapp/index.html`; no audio code. Each job
  shells out to the real `voiceiso run … --progress json --json`, so the page cannot drift from
  the engine. Uploads and outputs live in gitignored `webapp/work/jobs/` and expire after 12 h.
* **Not the plan's app.** T5 (mobile model) and T6 (Android app) are unchanged; this is a testing
  harness, and htdemucs is research-only (D-002) so it is not a shipping path.
* **Check run:** server on `:8801`; `GET /` → 200, `GET /api/models` lists `dsp-baseline` and
  `htdemucs` available, `mdx-extra` unavailable with its reason. `POST /api/jobs` with a 12 s
  synthesised music file (`-s balanced --model htdemucs`, MP3 out) → 2 chunks, 576000 samples,
  12.00 s, `htdemucs:4.0.1`, 91 s wall time, output downloadable (192 KB, decodes).
* **Not checked:** real music-with-speech material (no speech clips in this workspace), the video
  remux path through the browser, and the page's JS in a browser (only the HTTP endpoints were
  exercised). Synthetic sine chords are a poor separation test — htdemucs was not trained on them,
  and the loudness match restores level, so the 4.9 dB mean-volume drop measured here is not a
  quality number and is not the §4 attenuation.
