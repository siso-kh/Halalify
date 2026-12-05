# T0 — Scaffolding and safety net

**Branch:** `feat/T0-scaffolding` · **Depends on:** nothing · **Gate:** `pytest -q` green, CLI runs

Purpose: give every later task a test harness and an entry point so "functional feature"
means something from the first commit.

## Status: complete (23 tests green)

## Mini-steps

- [x] 0.1 Repo hygiene
      change: `.gitignore`, `pyproject.toml` (numpy runtime; pytest dev; `slow` marker),
      `scripts/setup_ffmpeg.sh`, `.venv` local.
      check: `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"` → ok;
      `.venv/bin/voiceiso --version` → `voiceiso 0.1.0`.
      done: install works from a clean state.
      deviation: no `requirements-dev.txt` (pyproject extras cover it); no apt/sudo in this
      container (`sudo: no new privileges`), so ffmpeg is a static build in gitignored `.tools/`
      resolved by `voiceiso.audio.ffmpeg` (see D-013).
- [x] 0.2 Package skeleton with an honest entry point
      change: `voiceiso/{__init__,errors,cli}.py`, `voiceiso/audio/{ffmpeg,probe}.py`;
      subcommand `probe` (+`--json`) and `--version`. No `run` stub registered before T4.
      check (real run, real file):
      `voiceiso probe /tmp/demo/talk.mp4` →
      `container: mov  codec: aac / 44100 Hz, mono, 3.000 s (132,300 samples) / video: h264 (will be remuxed…)`, exit 0.
      done: functional command with human and JSON output.
- [x] 0.3 Test fixtures without committing audio
      change: `tests/conftest.py` generates WAV/MP3/MP4 fixtures (modulated two-tone, silence,
      8 k/16 k/48 k/192 k, 3-channel, video with/without audio, empty, garbage) via ffmpeg.
      check: `pytest tests/unit/test_fixtures.py` → 4 passed.
      done: reproducible fixtures, zero binary files in git.
- [x] 0.4 Validation contract (F7 groundwork)
      change: `probe()` returns frozen `AudioInfo` and raises `InputNotFound` (4),
      `UnsupportedInput` (2), `CorruptInput` (3), `MissingTool` (5).
      check: `voiceiso probe /tmp/demo/nope.mp3` → `error: no such file: …`, exit 4;
      `voiceiso probe /tmp/demo/three.wav` → `error: … has 3 channels; only mono and stereo are supported`, exit 2.
      done: clear message, no traceback, stable exit codes.
      deviation: silence is **not** rejected in `probe` — a silent file is decodable and the
      "no noise amplification" behaviour belongs in the pipeline gate (T4 4.4). Recorded as D-014.
- [x] 0.5 CI
      change: `.github/workflows/tests.yml` (python 3.12, apt ffmpeg, `pip install -e ".[dev]"`, `pytest -q`).
      check: local equivalent `.venv/bin/pytest -q` → 23 passed in 1.9 s.
      done: one command reproduces CI locally.
- [x] 0.6 Docs skeleton
      change: README quickstart, `docs/tasks/` index, PLAN/WORKFLOW/DECISIONS/ENVIRONMENT links.
      check: link check script → 0 broken links.

## Tests introduced
`tests/unit/test_fixtures.py` (4), `tests/unit/test_probe.py` (12), `tests/unit/test_cli.py` (6).

## Evidence
```
$ .venv/bin/pytest -q
.......................                                                  [100%]
pytest exit: 0
```
