# Halalify — Voice Isolation (Phase 1)

Takes an audio or video file and returns a **voice-only** audio file: music, beats and
instrumental beds removed, speech clear, timeline unchanged, entirely on-device.

Phase 1 scope: Python reference engine + evaluation harness + minimal offline Android app.
System-wide capture and real-time playback are Phase 2.

## Start here

- [Plan](docs/PLAN.md) — phases, gates, branch and test policy
- [Tasks](docs/tasks/README.md) — per-task mini-steps, executed in order
- [Workflow](docs/WORKFLOW.md) — branch per feature, definition of done
- [Decisions](DECISIONS.md) — assumptions, deviations, open questions
- [Environment](docs/ENVIRONMENT.md) — what this machine can and cannot verify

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
