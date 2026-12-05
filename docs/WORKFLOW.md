# Workflow rules (how each feature is delivered)

## Branch per feature

```
main
 ├── feat/T0-scaffolding        (merged fast, it is just the skeleton)
 ├── feat/T1-eval-dataset
 ├── feat/T2-eval-harness
 ├── feat/T3-model-benchmark
 ├── feat/T4-reference-pipeline
 ├── feat/T5-model-optimization
 ├── feat/T6-android-app
 └── feat/T7-hardening
```

* Each branch starts from an up-to-date `main`, contains exactly one task, and stays
  reviewable on its own (`git diff main...feat/TX`).
* Dependencies are respected: T2 needs T1's manifest; T3 needs T2; T4 needs T3's model
  choice; T5 needs T4; T6 needs T5; T7 needs T6.
* If a later task reveals a defect in an earlier branch that is already merged, fix it in a
  small branch named `fix/<what>` and mention it in the task file — do not rewrite history.
* I do not push or merge to `main` unless you ask.

## Definition of done (every task)

1. Entry point works: a CLI subcommand and/or an app screen, run and shown, not only a test.
2. Tests written with the change and green (`pytest -q`), plus `mark:slow` suites where relevant.
3. Acceptance evidence stored in `docs/tasks/TX-*.md` (command + output, or the generated report).
4. `DECISIONS.md` updated: assumptions, deviations, open questions.
5. No unrequested scope: no extra UI, no extra formats, no dependencies that are not needed.

## Mini-step discipline

Each task file is a checklist. The format per step:

```
- [ ] 3.2 Cross-fade stitcher
      change: chunker.py adds triangular cross-fade over the 1 s overlap
      check:  pytest tests/unit/test_chunker.py -q   (duration exact, no discontinuity > x)
      done:   overlap regions sum to unity gain; duration == input within 0 samples
```

While executing, I tick steps and record the check result inline. If a step fails:

* fix inside the step (still one branch, still one task), or
* write `deviation:` with what changed and why, and continue.

Escalate to you (and wait) only for major changes: model family swap, output format change,
new heavy dependency with licensing impact, acceptance criteria change, or a target that
looks unreachable.

## Test layout

```
tests/unit/       pure functions: probe validation, chunk math, gate, loudness, naming
tests/pipeline/   full run with FakeSeparator (no weights, no network)
tests/eval/       metric math on synthetic signals with known ground truth
tests/slow/       real-model runs, marked @pytest.mark.slow
```

Rules:
* No test may touch the network. Dataset tests read only the manifest (audio is fetched
  explicitly via `eval/fetch_dataset.py`).
* Golden values are asserted against analytically derived expectations, not against
  whatever the code happened to output.
* Cancellation, corrupt input, and silence each get a dedicated test.
