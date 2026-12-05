# Workflow rules (how each feature is delivered)

## Branches: `feat/* → dev → main`

```
main      the latest version of the fully working app (only merges from dev, tagged)
 └── dev  integration: every finished + tested feature lands here
      ├── feat/T0-scaffolding      ✅ merged
      ├── feat/T1-eval-dataset
      ├── feat/T2-eval-harness
      ├── feat/T3-model-benchmark
      ├── feat/T4-reference-pipeline
      ├── feat/T5-model-optimization
      ├── feat/T6-android-app
      └── feat/T7-hardening
```

* **One task = one branch**, cut from an up-to-date `dev`, not from another feature branch.
  A feature branch contains exactly one task and stays reviewable on its own
  (`git diff dev...feat/TX`).
* **`dev` is the integration branch.** A task merges into `dev` only when its tests are green
  and its acceptance evidence is written into `docs/tasks/TX-*.md`.
* **`main` is released, working software.** `dev` merges into `main` only when the app runs
  end to end (never a half-finished task), and the merge is recorded in `CHANGELOG.md`.
  `main` is what you install/share; `dev` may be ahead of it by accepted, tested work.
* **Every change is committed and pushed.** Each branch is pushed as soon as it has a commit,
  so the remote is always a full backup and you can review a task without asking me for a
  patch. `dev` is pushed after each accepted merge. No force-pushes, no history rewrites.
* Dependencies are respected: T2 needs T1's manifest; T3 needs T2; T4 needs T3's model
  choice; T5 needs T4; T6 needs T5; T7 needs T6.
* A defect found in already-merged work is fixed on a small `fix/<what>` branch off `dev`,
  never by rewriting an old branch.
* Pushes go to `origin` over the authenticated cloud git; I never touch your credentials.

### Merge mechanics (used here)

```bash
git switch dev && git merge --no-ff feat/T1-eval-dataset -m "merge: T1 evaluation dataset"
git push origin dev
```

`--no-ff` keeps the feature boundary visible in `git log --graph`, which is what makes
"which task introduced this change" answerable later.

## Definition of done (every task)

1. Entry point works: a CLI subcommand and/or an app screen, run and shown, not only a test.
2. Tests written with the change and green (`pytest -q`), plus `mark:slow` suites where relevant.
3. Acceptance evidence stored in `docs/tasks/TX-*.md` (command + output, or the generated report).
4. `DECISIONS.md` updated: assumptions, deviations, open questions.
5. Branch pushed; task file status moved to `review`.
6. No unrequested scope: no extra UI, no extra formats, no dependencies that are not needed.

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

Each commit is small and named for the step it finishes (`feat(eval): 1.2 source registry and
resumable fetcher`), so `git log dev..feat/TX` reads as the mini-step list.

## Documentation duties

| File | Kept up to date when |
| --- | --- |
| `docs/tasks/TX-*.md` | every mini-step (tick + evidence line) |
| `DECISIONS.md` | every assumption, deviation, escalation |
| `docs/PLAN.md` | a phase/gate actually changes |
| `docs/WORKFLOW.md` | the process itself changes |
| `docs/reports/*.md` | generated evidence (dataset, benchmark, device) |
| `CHANGELOG.md` | each merge into `main` |

## Test layout

```
tests/unit/       pure functions: probe validation, chunk math, gate, loudness, naming,
                  manifest schema, text normalisation
tests/pipeline/   full run with FakeSeparator (no weights, no network)
tests/eval/       metric math on synthetic signals with known ground truth
tests/slow/       real-model runs, marked @pytest.mark.slow
```

Rules:
* No test may touch the network. Dataset tests read only the manifest and the generators.
* Golden values are asserted against analytically derived expectations, not against
  whatever the code happened to output.
* Cancellation, corrupt input, and silence each get a dedicated test.
