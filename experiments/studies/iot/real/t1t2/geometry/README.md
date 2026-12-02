# geometry — does the post-PCA transform change retrieval?

**Status: CURRENT (result folded into `REAL_PAIRS_REPORT`; no standalone report).** The geometry
sweep supplied the G2 choice used by every other T1/T2 study. Its generating records were never
committed (see the provenance gap in `REAL_PAIRS_REPORT`).

**Question.** After PCA, which transform of the features (G0 raw, G1 centred, G2 standardised +
L2, G3 per-subject) makes matching work, and does a learned diagonal `θ` beat cosine **within the
same geometry**?

## Entry points

| file | question |
| --- | --- |
| `run.py` | the sweep: `--geometries` × `--arms` × `--ks` × `--ms` × draws |
| `reproduce.py` | the pre-refactor reproduction gate: two known cells must land within 0.01 of the frozen values |

## Run

```bash
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.t1t2.geometry.run \
  --ks 64 128 --ms 100 300 --geometries G2 G3 --arms cosine learned --draws 0 1 2
```

The `reproduce.py` gate is run before trusting a refactor:

```bash
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.t1t2.geometry.reproduce
```

## Outputs and report

Records go to `experiments/out/geometry/` (git-ignored). The citable result is the geometry
section of `reports/current/REAL_PAIRS_REPORT.md`; its table states K, m and draws. The G2 choice
is also restated in `studies/iot/real/t1t2/metric_learning/README.md` and `sanity/README.md`.

## Open

- The full-resolution and learned-encoder geometries were never measured (`REAL_PAIRS_REPORT` §6).
- This directory has no independent record, so a clone can read the report but cannot re-derive the
  numbers; regenerating them is the open provenance item.
