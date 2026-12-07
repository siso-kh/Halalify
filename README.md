# Halalify — Voice Isolation (Phase 1)

Takes an audio or video file and returns a **voice-only** audio file: music, beats and
instrumental beds removed, speech clear, timeline unchanged, entirely on-device.

Phase 1 scope: Python reference engine + evaluation harness + minimal offline Android app.
System-wide capture and real-time playback are Phase 2.

## Start here

- [Plan](docs/PLAN.md) — phases, gates, branch and test policy
- [Tasks](docs/tasks/README.md) — per-task mini-steps, executed in order
- [Workflow](docs/WORKFLOW.md) — branch per feature, definition of done
- [Handoff](docs/HANDOFF.md) — where the work stands right now and what the next session does first
- [Decisions](DECISIONS.md) — assumptions, deviations, open questions
- [Environment](docs/ENVIRONMENT.md) — what this machine can and cannot verify

## What each stage added

Work is staged: one branch per stage (`feat/T*`), merged into `dev` with `--no-ff`, and **kept**
afterwards — no branch is deleted, so the history behind any decision stays readable. `main`
receives `dev` only when the app runs end to end.

| Stage | Branch | Added | Why it matters for the app |
| --- | --- | --- | --- |
| T0 | `feat/T0-scaffolding` | `voiceiso` package, `probe` command, typed errors, CI, 23 tests | the app has to know what it was handed — container, codec, sample rate, duration, corrupt or unsupported — before it processes a single sample |
| T1 | `feat/T1-eval-dataset` | a 50-clip evaluation set built from pinned corpora plus synthesised music, a committed manifest, and an audit report | every later claim ("removed 20 dB of music", "the words are still intelligible") is measured against known ground truth instead of an opinion |
| T2 | `feat/T2-eval-harness` | one command that scores any separator on the set: WER delta via Whisper, music attenuation, speech preservation, dropouts, clipping, RTF — plus A/B audio and a blind key | the work statement's targets are comparative, so this is the instrument every model decision (T3), optimisation (T5) and app build (T6) is judged with |

### T1 — the evaluation set (`feat/T1-eval-dataset`, merged into `dev`)

**What it is.** 50 clips, 21.4 min, all rebuilt by one command from pinned sources:

| Category | Clips | Built from |
| --- | --- | --- |
| `lecture-music` | 8 | real speech + a full band at +10 / 0 / −5 dB |
| `news-bed` | 8 | real speech + a sparse bed, music under talk |
| `spoken-instruments` | 6 | speech + plucked/bowed beds (pitched interference in the formants) |
| `conversation` | 6 | two speakers overlapping, bed underneath |
| `phone-noisy` | 6 | 8 kHz round trip, 300–3400 Hz band, soft clip, noise floor |
| `music-only` | 8 | beds alone — attenuation ground truth |
| `speech-only` | 6 | clean speech — the regression guard |
| `silence` | 2 | digitally silent input |

**Why this step is what makes the app possible.** The product promise is "music gone, speech
clear, no gaps", and none of those three can be checked by ear at scale:

* `music-only` clips say exactly what *should* disappear, so attenuation is a number in dB, not
  an impression.
* `speech-only` clips are bit-identical to their source, so a separator that "removes music" by
  chewing on speech fails immediately — priority 1 in the work statement.
* Mixes are built with the speech stem fixed and the bed moved to a **measured** SNR, and that
  ratio is written into every clip's recipe (worst error across the set: 0.000 dB).
* The phone chain reproduces the worst realistic input (band-limited, 8 kHz, clipped, noisy),
  which is what a phone recording of a lecture actually sounds like.
* English and Arabic (`en=20`, `ar=20`) come from two permissive corpora; nothing third-party is
  committed.
* `eval/local/` is the one committed audio folder, for your own recordings (D-022) — real
  nasheed/live material the synthetic set cannot supply.
* `eval/manifest.json` is the contract every later stage reads: the harness (T2) scores against
  it, and the Android benchmark (T6) reports on the same clips.

**Reproduce it** (audio is rebuilt, never committed — D-003):

```bash
.venv/bin/python -m eval.make_dataset        # fetch → speech bank → beds → mixes → manifest → report
.venv/bin/python -m eval.validate_manifest eval/manifest.json --stats --strict
.venv/bin/python -m eval.local --check       # your own clips in eval/local/, if any
```

From an empty `eval/data/` this takes ~47 s on 2 vCPU, produces 2 991 files (~1 GB), and ends
with the same manifest checksum the repository holds. [`docs/reports/dataset.md`](docs/reports/dataset.md)
is generated from the manifest and re-checks every file hash.

### T2 — the measurement harness (`feat/T2-eval-harness`, merged into `dev`)

**What it is.** `python -m eval.harness` scores a *pipeline* — anything with `run(samples, sr) →
samples`, so a passthrough, a fake, Demucs or the Android export — over the manifest and writes
`eval/results/<run-id>/`: `results.json` (per clip), `report.md` (the table), `ab/` (listening
files) and `blind_key.json`.

**What it measures, and why each one exists:**

| Metric | What it answers |
| --- | --- |
| **WER delta** (Whisper `small`, int8) | priority 1: did the words survive? Transcribed input and output against the same reference; positive = worse |
| **Music attenuation** | priority 3: on `music-only` clips, the level drop in dB *is* the removal |
| **Speech preservation** | on `speech-only` clips the level must stay at 0 dB — a separator that "removes music" by turning everything down fails here |
| **Dropouts / introduced jumps** | priority 2: audio present in the input, missing or spliced in the output |
| **Clipping, DC offset, peak** | the damage a listener hears as crackle or thump |
| **RTF + peak RSS** | priority 4: pipeline time over audio time, and memory |

**Why this step matters for the app.** Every claim the product makes is comparative — "clearer
than the raw recording", "music removed", "nothing cut". Without this harness those are opinions,
and a model that merely turns the volume down could pass a listening test. The harness also
produced the calibration that makes it trustworthy: a passthrough scores exactly +0.00 WER points,
0.000 dB level change and zero artifacts on all 50 clips, while a deliberate 600 ms mute is caught
by the dropout detector on every clip and raises WER where words were lost.

**Reproduce it**

```bash
.venv/bin/pip install -e ".[dev,eval,eval-wer]"   # eval-wer pulls faster-whisper (D-025)
.venv/bin/python -m eval.harness --manifest eval/manifest.json --pipeline passthrough
.venv/bin/python -m eval.harness --clips lec-en-01 --pipeline mute --mute-at 5 --mute-ms 600
```

Weights download once into `eval/models/` (gitignored, 464 MB). The baseline report is committed
at [`docs/reports/harness-baseline.md`](docs/reports/harness-baseline.md). A full-manifest run with
Whisper takes ~5 minutes here; a real separator will take longer, so runs are resumable
(`--resume`, per-clip cache).

## Setup

Requires Python 3.11+ and ffmpeg. This container has no root, so ffmpeg is fetched as a
static build into `.tools/` (gitignored):

```bash
./scripts/setup_ffmpeg.sh            # skip if `ffmpeg` is already on PATH
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

## Use

```bash
.venv/bin/voiceiso --version
.venv/bin/voiceiso probe speech.mp3            # human-readable summary
.venv/bin/voiceiso probe --json speech.mp4     # machine-readable
```

`voiceiso run` (the actual isolation command) arrives with task T4 — no placeholder is
registered before it works.

## Tests

```bash
.venv/bin/pytest -q              # fast suite, no model weights, no network
.venv/bin/pytest -q -m slow      # real-model runs (T3+)
```

Exit codes: `0` ok · `1` unexpected · `2` unsupported input · `3` corrupt input ·
`4` file not found · `5` missing tool (ffmpeg/model runtime) · `130` cancelled.
