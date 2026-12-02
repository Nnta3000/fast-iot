# entropic_vs_relaxed — can the entropic arm be dropped for T1/T2?

**Status: PARTIAL — both runs stopped mid-grid; no report, no citable result.** Two output
directories exist: `out/entropic_vs_relaxed/` (stopped after m=50 and m=100 at K=64) and
`out/entropic_vs_relaxed_m300/` (stopped mid-grid at K=64, draw 1). See
`reports/EXPERIMENTS.md` #29–#30.

**Question.** On the same features, splits, labels and scoring, does the **entropic** objective beat
the **relaxed regret LP** — or can the entropic variant be dropped for this task?

The study is a factorial design over the three asymmetries of the earlier comparisons:

| axis | levels |
| --- | --- |
| objective | relaxed LP vs entropic master |
| constraint | box ∩ simplex (`rel` by CV) vs pure simplex |
| ε | none vs CV-selected `rel_eps` |
| solver | CuPDLPx vs SLSQP |

All cells share the fixed 400-pair pool, `holdout_draw = 0`, 3 draws, the same labelled-subject
sampling and the same `matching_hit` score.

## Run

```bash
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.t1t2.entropic_vs_relaxed.run \
  --ks 64 128 --ms 50 100 300 --max-iterations 3000 --lp-solver cupdlpx
```

## Outputs and report

Records go to `experiments/out/entropic_vs_relaxed*/` (git-ignored). There is **no report**;
the EOT family index is `reports/current/eot/README.md`, and the objective definitions are in
`GLOSSARY.md`. The study should not be cited until the grid is completed and a report exists.

## Open

- Complete the grid (the two partial runs cover K=64 only) and write `reports/current/` entry, or
  retire the driver to `legacy/`.
- The result decides whether the EOT line is relevant to the T1/T2 pairing task; the EOT reports
  themselves answer a different (planted-instance) question.
