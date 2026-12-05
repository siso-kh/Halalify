# T7 — Hardening

**Branch:** `feat/T7-hardening` · **Depends on:** T6 · **Gate:** no crashes, no truncated outputs, evidence table

Acceptance: long files (60+ min), low storage, low battery, thermal throttling, backgrounding,
corrupt input — no crashes, no partial or silently truncated outputs.

## Desktop (fully testable here)

- [ ] 7.1 Corruption fuzz: truncated mp3/wav/mp4, wrong container, 0-byte, garbage header,
      absurd metadata (duration = 10 h) → typed errors, exit codes, no traceback, no output file.
      check: `pytest tests/hardening/test_corrupt.py` (parametrized over fixtures).
- [ ] 7.2 Long file: 60 min synthetic speech+music, processed headlessly; assert sample count,
      flat memory (RSS sampled every 10 s, growth < 100 MB), resumable after interrupt.
      check: detached run + log, report in `docs/reports/hardening.md`.
- [ ] 7.3 Low storage: tmpfs with ~100 MB free → fail early with a clear message, temp cleaned.
      check: `test_low_disk.py` (skips if tmpfs unavailable).
- [ ] 7.4 Interrupt/kill safety: SIGINT/SIGKILL mid-run → no `*.part` left at destination,
      no half file with a valid-looking name.
      check: `test_interrupt.py`.
- [ ] 7.5 Silent and near-silent input: no noise amplification, no NaN, clean short output.

## Device (checklist for you)

- [ ] 7.6 Thermal/battery: 30 min processing session on 2 devices, record time + temperature +
      whether the OS killed the app.
- [ ] 7.7 Backgrounding: home button mid-run; app resumes or restarts cleanly, never shows a
      "done" state with a missing file.
- [ ] 7.8 Airplane mode + no network permission re-check.

## Report
`docs/reports/hardening.md`: table of scenario → expected → observed → verdict, with explicit
`not verified` rows for anything only you can run.
