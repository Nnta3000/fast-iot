# synthrad — paired MR→CT recovery on SynthRAD2023 brain

**Status: CURRENT (2026-11-19).** Multi-driver study: data audit, protocol, pair recovery, solver
scaling, and the hierarchy arm. Citable numbers live in the reports listed below, not here.

**Question.** On registered MR/CT slices, does a cost learned by inverse OT recover the true
`(patient, z_index)` pair better than a plain feature or pixel distance — and how does the solver
behave on the way?

**Why the ground truth is exact.** SynthRAD ships MR and CT resampled onto the same voxel grid, so
`id = (patient, z_index)` is exact and needs no registration. The score is against that id, never
against another method.

## Data and split

- 180 patients (60 per centre A/B/C), 1 mm, shared grid; centre B is post-gadolinium.
- Split (`split_v2.py`, seed 2024, stratified): **FIT 105 / DEV 45 / FINAL TEST 30**. The test set
  has never been touched.
- Preprocessed slice cache: `cache/slices/` (rebuildable; see `experiments/scripts/`).

## Entry points

| driver | question |
| --- | --- |
| `probe.py` | Phase 1 data audit: are the centres comparable and the slices valid? |
| `split_v2.py` | write the FIT/DEV/TEST split manifest |
| `gate1.py` | the retired compatibility gate (superseded; see `reports/superseded/synthrad_gate.md`) |
| `v2_run.py` | the v2 evaluation driver: pair recovery against the ground-truth id |
| `recovery.py` | scoring primitives (`exact_hit`, `patient_hit`, oracle assertion) |
| `cheap_items.py` | plain-pixel baselines (MSE/correlation) and the paired soft-vs-bone table |
| `phase_a.py` | why one `m=600` dense LP took 178 s vs 0.4 s at `m=300` |
| `phase_b.py` | loop vs dense LP on the **same** instance (bracket containment) |
| `phase_c.py` | loop scaling in `m` (600, 2000; `m ≥ 3000` is outside this machine's memory) |
| `stage0_pivot.py` | is the master or the separation scan the per-round bottleneck? |
| `stage1_hierarchy.py` | does a two-level coarse-to-fine warm start pay? |
| `quad_task.py` | does quadratic iOT do the task, rather than merely converge? |
| `step1_f_min.py`, `step1b_f_min_dual.py` | how large must a restricted edge set `F` be? |

## Run

```bash
# the protocol and split
PYTHONPATH=. .venv/bin/python -m experiments.studies.iot.real.synthrad.split_v2

# pair recovery (needs data/ and CUDA; ~7 GB peak with features)
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.synthrad.v2_run

# solver checks
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.synthrad.phase_b --m 300
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.synthrad.phase_c --ms 600 2000
```

## Outputs

Run output goes to `experiments/out/<study>/`; the committed records are in
`experiments/out/records/synthrad_probe/` (`records.json`, `run.log`, `split_manifest.json`,
`metric_gate_*.json`). The F4 feature records (`out/synthrad_v2/`, `out/synthrad_cheap/`) are
git-ignored, and F4's caption says so.

## Reports

- `reports/current/synthrad_plan_v2.md` — the evaluation protocol (yardstick, split, arms).
- `reports/current/synthrad_recovery.md` — the small-sample probe result (superseded as an
  evaluation by v2, kept for provenance).
- `reports/current/hierarchy_warm_start.md` — the hierarchy arm: **negative** under its
  pre-registered rule.
- `reports/STATE.md` — the durable split, verified numbers, decisions and resource rules.
- `reports/current/SERVER_TESTS_REPORT.md` — the GPU-path runs, including the same loop.

## Open

- The v2 result at the full DEV pool is the current evaluation; `STATE.md` §5 lists what is still
  unresolved (paired noise estimate, larger pool, pelvis, FINAL TEST).
- `m ≥ 3000` is not runnable here: the separation scan holds `O(m²)` in the current path.
- `gate1.py` and the quadratic family are historical; do not cite them as current.
