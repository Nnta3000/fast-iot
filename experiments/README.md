# experiments

Experiments for inverse OT and for the OT solvers it uses. Run from the repository root after
`pip install -e .`.

**This file is the index.** If you are looking for "the current code", it is
`studies/iot/harness/` (iOT/OT machinery) plus `studies/` (the science). Flow-matching studies use
`src/flow_matching/` instead.

## Rendered documentation

`mkdocs serve` builds a site from these Markdown files and from the `src/iot` docstrings:
`iot_docs/generate.py` creates the pages, `iot_docs/HOWTO.md` explains the layout, and the
top-right **EN / 中文** switch toggles bilingual docstrings. The generated tree is git-ignored;
the Markdown here remains the source of truth.

## The split that matters: real data vs synthetic

Experiments answer two different kinds of question, and the directories say which:

| directory | data | question |
|---|---|---|
| **`studies/iot/real/`** | **real data** (T1/T2 MRI, SynthRAD MR/CT, FAUST, NYC taxi, DHS marriage) | does inverse OT recover the right partner or cost? |
| **`studies/iot/synthetic/`** | **generated in-process** | does the solver solve it, how fast, does it certify? |
| **`studies/ot/`** | **generated point clouds** | HELLO-OT component cost: scan, inner solver, CuPDLPx master |
| **`studies/flow_matching/`** | toy generative data | does an exact/global coupling beat minibatch OT at equal steps? |
| **`studies/flow_matching/headroom/`** | toys + CIFAR-10 | is there headroom beyond W2 OT for a model-aligned / teacher coupling? |
| **`studies/flow_matching/cost_learning/`** | toy generative data | does a learned cost beat fixed L2 on a soft-target / anchor objective? |
| **`studies/one_step/`** | toy generative data | can a one-step generator learn a target without an ODE or a coupling? |
| `benchmarks/` | frozen instances | cross-method comparison under a fixed protocol |
| `studies/iot/harness/` | — | iOT/OT-only machinery: config, preprocessing, splits, records, metrics, gates |

Everything else is support or history: `reports/` (what to cite), `theory/` (proofs), `out/`
(run results, git-ignored), `legacy/` (retired code, git-ignored).

## Directory map

```
experiments/
├── studies/
│   ├── iot/
│   │   ├── harness/             iOT/OT-only machinery — not for flow matching
│   │   ├── real/                t1t2/, synthrad/, faust/, nyc_taxi/, dutch_marriage/
│   │   └── synthetic/           scaling/, marginals/, families/, methods/,
│   │                            multi_observation_sparse/, planted_shared_theta/,
│   │                            inverse_cost_recovery/
│   ├── ot/                      hello_scan_benchmark, hello_solver_benchmark,
│   │                            cupdlpx_master_benchmark
│   ├── flow_matching/
│   │   ├── coupling/            v1/v2 coupling-pool study (toys)
│   │   ├── headroom/            headroom beyond W2 OT: toys + CIFAR server script
│   │   └── cost_learning/       learned cost on toys (soft-target / anchor arms)
│   └── one_step/
│       ├── drifting_two_gaussians/  Gaussian -> two-Gaussian drifting toy (2-D)
│       ├── eight_gaussians_grid/    full 8-Gaussians pure/pMF drift grid
│       ├── mean_flow_toys/          MeanFlow basic check on native 2-D toys
│       ├── mean_flow_swiss_roll/    MeanFlow x-vs-u on projected Swiss rolls
│       ├── mean_flow_swiss_roll_5k/ 5k matched-parameter Swiss-roll check
│       ├── multistep_8gaussians/    multi-step IntermediateMultiDrift on 8-Gaussians
│       ├── pure_drift_8gaussians/  pure drift losses on 8-Gaussians
│       └── two_time_drift_toys/     gradual (r,t) drift on native 2-D toys
├── benchmarks/                  frozen cross-method contract (PROTOCOL.md)
├── theory/                      CONVERGENCE_PROOF.typ, HierarchicalIOT.typ
├── reports/                     citable results; reports/README.md is the index
├── out/                         ALL run output (git-ignored) — studies write experiments/out/<study>/
└── legacy/                      retired: the frozen core/ tree, gpu_bench/, external/  (git-ignored)
```

**`out/` is the only place results are written.** Drivers do not carry their own `out/`, so you
always know where to look. Each run also writes its own `run.log` (timestamped, per-step elapsed)
next to its `records.json` — a long job that is launched with plain `python -u` still leaves a record.

## Study ↔ report map

Every leaf study directory has a local `README.md` with the question, entry points and run command.
**Citable numbers live in the reports**, not in the study READMEs (except where a README is marked
"canonical report"). A report may cover more than one study; the mapping is explicit here.

### `studies/iot/real/`

| study | question | report |
|---|---|---|
| `t1t2/geometry` | which post-PCA transform makes retrieval work (G0–G3)? | `current/REAL_PAIRS_REPORT.md` |
| `t1t2/pool` | which of the selected pairs can be trusted (precision at coverage)? | `current/REAL_PAIRS_REPORT.md` |
| `t1t2/nmi` | NMI + Hungarian vs cosine + OT vs the learned cost | `current/NMI_PAIRING_REPORT.md` |
| `t1t2/metric_learning` | InfoNCE / Sinkhorn-InfoNCE / CCA / residual vs relaxed iOT | its `README.md` (canonical) + F2 |
| `t1t2/sanity` | do the five sanity hypotheses hold? | `current/SANITY_CHECKS_REPORT.md` |
| `t1t2/entropic_metric` | does the entropic master learn useful T1/T2 weights? | its `README.md` (canonical, exploratory) |
| `t1t2/entropic_vs_relaxed` | can the entropic arm be dropped for T1/T2? | none — partial, stopped |
| `synthrad` | does iOT recover the true `(patient, z)` pair? | `current/synthrad_recovery.md`, `current/synthrad_plan_v2.md`, `current/hierarchy_warm_start.md` |
| `faust` | does a learned θ transfer to unseen subjects? | `current/FAUST_PRELIMINARY_REPORT.md`, `current/FAUST_CORRESPONDENCE_REPORT.md`, `current/PAIRING_GATE_REPORT.md` |
| `nyc_taxi` | does the relaxed formulation generalise across time windows? | its `README.md` (study report) |
| `dutch_marriage` | does relaxed inverse OT recover a useful cost on the classic DHS marriage matrix? | its `README.md` (canonical, **negative** sanity check) |

### `studies/iot/synthetic/`

| study | question | report |
|---|---|---|
| `scaling` | where does the solve exceed 2 s in `(m, n, K)`? | `superseded/SCALING_REPORT.md` |
| `marginals` | uniform vs Gaussian / GMM marginals: structure and cost | `superseded/MARGINAL_REPORT.md` |
| `families` | diagonal / quadratic / low-rank (+ tiny-`n` PSD) | `superseded/FAMILY_REPORT.md` |
| `multi_observation_sparse` | one shared cost from many sparse plans, memory-linear | `notes/MULTI_OBSERVATION_SPARSE_REPORT.md` |
| `planted_shared_theta` | shared-cost recovery with a planted same-zone/offset control | `reports/current/` |
| `inverse_cost_recovery` | relaxed arm on Ma et al.'s cost-recovery benchmark | `reports/current/` |
| `methods` | the e0–e3 reference questions from `AGENTS.md` §5 | none (reference/toolbox) |

The scaling, marginals and families studies are driven by `studies/iot/harness/lib/` generators (`planting`,
`marginals`, `families`) and `studies/iot/harness/lib/runner.py`; every record carries a full `RunSpec`, so
results from different studies merge and cite directly.

### `studies/ot/`

| study | question | report |
|---|---|---|
| `hello_scan_benchmark.py` | is the torch scan bit-identical and how much faster? | `reports/components/HELLO_SCAN_REPORT.md` |
| `hello_solver_benchmark.py` | HELLO vs POT as the inner exact-OT solver | `reports/components/HELLO_SOLVER_REPORT.md` |
| `cupdlpx_master_benchmark.py` | CuPDLPx vs HiGHS on the master LP | `reports/components/CUPDLPX_MASTER_REPORT.md` |

### `studies/flow_matching/`

Forward OT for generative modelling. The training code is `src/flow_matching`; these directories
are configs, thin runners and analysis. `studies/flow_matching/README.md` is the index.

| subdirectory | question | report |
|---|---|---|
| `coupling/` | v1/v2 coupling-pool study on toys | `coupling/README.md` (v2; v1 superseded) |
| `headroom/` | headroom beyond W2 OT: toys + CIFAR-10 | `headroom/README.md`, `LEVEL0_*` reports |
| `cost_learning/` | learned/fixed alternative cost on toys | `cost_learning/README.md`, `RESULTS*.md` |

Records keep their historical names under `out/records/flow_matching_coupling_v{1,2}/`,
`out/flow_matching_headroom/` and `out/flow_matching_cost_learning/` (git-ignored).

### `studies/one_step/`

One-step generative methods: a generator is trained so that sampling is a **single forward pass**,
with no ODE, no time variable and (for drifting) no coupling. The shared trainers are
`src/flow_matching/trainers/drift/` and `src/flow_matching/trainers/mean_flow/`; this is a
separate axis from the coupling studies because there is no NFE sweep and no pair-based plan to
compare.

| subdirectory | question | report |
|---|---|---|
| `drifting_two_gaussians/` | does a one-step drifting generator move Gaussian noise to a two-Gaussian target, and what does the evolution look like? | `drifting_two_gaussians/README.md` (canonical) |
| `eight_gaussians_grid/` | full 8-Gaussians grid: pure drift vs pMF vs pMF+drift hybrids with shared parameters | `eight_gaussians_grid/README.md` (pure drift beats hybrids; pMF poor at 1e-3) |
| `mean_flow_toys/` | does the current MeanFlowTrainer produce a usable one-step distribution on the native 2-D toys? | `mean_flow_toys/README.md` (under-budget observation) |
| `mean_flow_swiss_roll/` | does x-prediction stay on a projected Swiss-roll manifold and beat u-prediction as D grows? | `mean_flow_swiss_roll/README.md` (x-vs-u reproduced; x underfit) |
| `mean_flow_swiss_roll_5k/` | can x-prediction produce a usable one-step sample at 5k with the paper-style 7x256 MLP on a noisy projected Swiss roll? | `mean_flow_swiss_roll_5k/README.md` (x-vs-u clear; x underfit) |
| `two_time_drift_toys/` | does gradual (r,t) drift improve one-step pMF over corner-only and pMF alone? | `two_time_drift_toys/README.md` (corner wins; gradual no gain) |
| `pure_drift_8gaussians/` | do the pure IntermediateDrift/IntermediateMultiDrift losses train 8-Gaussians, compared with drifting alone? | `pure_drift_8gaussians/README.md` (Drift best; intermediate losses worse) |
| `multistep_8gaussians/` | does composing a pure IntermediateMultiDrift model on decreasing time grids improve 8-Gaussians? | `multistep_8gaussians/README.md` (K=8 best; improves K=1, below floor) |

Records are under `out/one_step/` (git-ignored). The drifting figure is `F15_drift_two_gaussians`;
the same study has the first isolated `gaussian` vs `gaussian_noised` field diagnostic. The
MeanFlow check is a study-local diagnostic, not an F-number and not a paper figure.

### `benchmarks/`

Frozen cross-method instances. `benchmarks/PROTOCOL.md` is the contract; GPU runs are in
`current/SERVER_TESTS_REPORT.md`; records are in `benchmarks/out/` (git-ignored).

Two report-only lines have no study directory:

| report | why |
| --- | --- |
| `reports/current/NSR_ARM_REPORT.md` | the NSR/NICP vehicle was abandoned; release/server access is the blocker |
| `reports/current/E5_SCOPE.md` | scope only, never run |

Status vocabulary is defined in `reports/GLOSSARY.md`; the reports index is `reports/README.md`.

## Running

```bash
# real-data study (needs data/, see data/README.md)
PYTHONPATH=/home/agent/Documents/dpm-inverse-ot \
  .venv/bin/python -u -m experiments.studies.iot.real.t1t2.nmi \
    --ks 256 --ms 100 300 --draws 0 1 2 --solver cupdlpx

# synthetic study
PYTHONPATH=/home/agent/Documents/dpm-inverse-ot \
  .venv/bin/python -u -m experiments.studies.iot.synthetic.scaling \
    --family quadratic --marginal gmm --ms 200 800 3200
```

Output lands in `experiments/out/<study>/` with its `run.log`.

## The rule: no one-off drivers

**Every experiment is a study, and every study has the same shape:**

```
studies/<axis>/<study>/
├── README.md     what question it answers, the exact command, the result
├── run.py        the driver: config + one fit call + records. Nothing else.
└── analyse.py    optional: turns records into tables/figures
```

A driver may be **short**. It must not contain:

- its own data preamble (load split, discover, stream, reduce, subset) — that is
  `studies/iot/harness/datasets.py`;
- its own solver assembly (`plan`, `theta_set`, `RegretMasterSolver`, `fit_full_lp`) — that is
  `studies/iot/harness/solver.py`;
- its own JSON schema — that is `experiments/records.py`.

If answering a question would need a new file, first ask whether it is a **new axis value** for an
existing study (`--family`, `--marginal`, `--k`, `--engine`). It usually is.

**Never write a second file to re-ask a question an existing file already asks.** That is how
`quadratic.py`, `loop_quadratic.py`, `quad_task.py` and `quadratic_f2.py` came to exist — four
files, one question. Files that do this are retired to `legacy/`, not extended.

## Conventions

- **A number belongs in a report only with its config** (instance, `K`, seed, budget, code path,
  backend). If you cannot state the config, the number is not usable (`AGENTS.md` §7.1).
- **Backend is stated in every table**: `cupdlpx` (the production path) or `highs` (reference only).
- **A pairing metric must pass `studies/iot/harness/discriminates.py`** before it is used to evaluate anything:
  it must beat the **same-centre** control, not just the random floor.
- **A learned θ is applied in the space it was fitted in**, asserted in code, not by comment.
- **No silent fallbacks**: a failed fit prints `FAILED` and is excluded; it is never replaced by
  cosine or by uniform θ.
- Negative results are reported plainly.

See `AGENTS.md` for the full contract and `reports/README.md` for what to cite.
