# Task index

Execute in order. One task = one branch off `dev` = one reviewable diff, pushed as soon as it
has a commit. `dev` integrates accepted tasks; `main` only receives a `dev` that runs end to
end. See `docs/WORKFLOW.md`.

| Task | Branch | Status | Gate |
| --- | --- | --- | --- |
| [T0 Scaffolding](T0-scaffolding.md) | `feat/T0-scaffolding` | accepted (in `dev`) | `pytest -q` green (23), CLI runs |
| [T1 Dataset](T1-eval-dataset.md) | `feat/T1-eval-dataset` | accepted (in `dev`) | manifest validates strict at 50 clips, one-command rebuild byte-identical |
| [T2 Harness](T2-eval-harness.md) | `feat/T2-eval-harness` | accepted (in `dev`) | one command → table + A/B audio; baseline calibrated at +0.00 pt / 0 artifacts |
| [T3 Benchmark](T3-model-benchmark.md) | `feat/T3-model-benchmark` | in progress (plan recorded) | ranked report + sign-off |
| [T4 Reference pipeline](T4-reference-pipeline.md) | `feat/T4-reference-pipeline` | planned | F1–F7 tested, §4 measured |
| [T5 Optimization](T5-model-optimization.md) | `feat/T5-model-optimization` | planned | mobile model + ≤1 WER point delta |
| [T6 Android app](T6-android-app.md) | `feat/T6-android-app` | planned | builds; device checklist delivered |
| [T7 Hardening](T7-hardening.md) | `feat/T7-hardening` | planned | no crashes, no truncated outputs |

Status values: `planned` → `in progress` → `review` (tests green, pushed, awaiting you) →
`accepted` (merged into `dev`).
