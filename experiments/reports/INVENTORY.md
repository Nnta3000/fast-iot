# What is under `reports/`

A housekeeping view: what files exist, what each one is for, and what is still wrong. The **single
source of truth for "what is where"** is `README.md` §2 — this file does not repeat the table, it
counts and audits it.

The rule this folder exists to enforce: **a number belongs in a report only if its config
(instance, `K`, seed, budget, code path) is stated in the same report, and its record exists.**
Raw data belongs in `experiments/out/` (git-ignored) — what is here is what we are prepared to
defend.

**Last audited 2026-11-19.**

---

## 1. Current count

| kind | count | where |
|---|---|---|
| Orientation | 6 | `reports/{README,STATE,EXPERIMENTS,INVENTORY,CHANGELOG,GLOSSARY}.md` |
| Current result reports | 12 | `reports/current/*.md` (T1/T2, SynthRAD, FAUST, NSR, pairing gate, sanity, server) |
| **EOT files** | 7 (5 reports + index + plan) | `reports/current/eot/` |
| Component reports | 3 | `reports/components/` |
| Superseded reports | 6 | `reports/superseded/` (all banner-carrying) |
| **Committed data records** | 7 files, ~540 kB | `experiments/out/records/` (**not** this folder) |
| Retired reports | 12+ | `experiments/legacy/reports/` |

`reports/` is Markdown only. Data was moved out on 2026-10-30. The five `T3_*.md` / `HIERARCHY_*`
files that used to sit at the top of this folder were moved into `current/` on 2026-11-05
(`CHANGELOG.md`).

## 2. The files, grouped by role

### 2.1 Orientation

| file | role |
|---|---|
| `README.md` | **the index** — every report once, with question, state, record, supersession. Start here |
| `STATE.md` | durable state: goal, split, verified results with paths, decisions, backlog, resource rules |
| `EXPERIMENTS.md` | the flat list of every experiment (55 items in seven groups), with its status |
| `CHANGELOG.md` | organisational changes, newest first |
| `GLOSSARY.md` | definitions of `EOT`, `relaxed iOT`, `rel`, `rel_eps`, `F`, `S`, `B`, `hit`, … |
| `INVENTORY.md` | this file |

### 2.2 Current result reports

| file | data | question |
|---|---|---|
| `current/SERVER_TESTS_REPORT.md` | synthetic | consolidated A100 runs of the GPU-only path. Driver paths inside are stale — `README.md` §4 |
| `current/FAUST_PRELIMINARY_REPORT.md` | real (3D) | FAUST pre-flight gates 6.0–6.3 |
| `current/FAUST_CORRESPONDENCE_REPORT.md` | real (3D) | held-out θ transfer on subject-disjoint FAUST pairs |
| `current/PAIRING_GATE_REPORT.md` | real (3D) | balanced transport vs per-point argmin on a fixed cost |
| `current/NSR_ARM_REPORT.md` | real (3D) | negative result: why the NSR/NICP vehicle was abandoned |
| `current/REAL_PAIRS_REPORT.md` | real | T1/T2 pool recovery, controls, baselines — **markdown only, no record** |
| `current/NMI_PAIRING_REPORT.md` | real | NMI + Hungarian vs cosine/OT vs the learned cost — **record absent** |
| `current/SANITY_CHECKS_REPORT.md` | real + synthetic | the five sanity hypotheses: capacity, learning curve, losses, transfer, identifiability |
| `current/synthrad_recovery.md` | real | SynthRAD pair recovery against ground truth |
| `current/synthrad_plan_v2.md` | real | the agreed evaluation protocol |
| `current/E5_SCOPE.md` | real | scope only; never run |
| `current/hierarchy_warm_start.md` | real | coarse-to-fine warming — negative for the relaxed variant |
| `current/eot/*.md` | synthetic | the EOT family — index in `current/eot/README.md` |

### 2.3 Component / backend reports

`components/CUPDLPX_MASTER_REPORT.md` (adapter current, measurements historical vs HiGHS),
`components/HELLO_SCAN_REPORT.md` (diagonal-only scope), `components/HELLO_SOLVER_REPORT.md`
(historical).

### 2.4 Superseded but retained

`superseded/SCALING_REPORT.md`, `MARGINAL_REPORT.md`, `FAMILY_REPORT.md`, `BENCHMARK_EXACT_REPORT.md`,
`MEASUREMENT_NOTES.md` (retired CPU path), `synthrad_gate.md` (replaced by `current/synthrad_recovery.md`).
All six now carry a `Status: HISTORICAL` banner.

### 2.5 Committed data records

| path | contents | used by |
|---|---|---|
| `out/records/metric_learning/records.json` | 189 rows, 7 arms, `k ∈ {64,128,256}`, `m ∈ {50,100,300}`, 3 draws | F2 |
| `out/records/metric_learning/run.log` | provenance | — |
| `out/records/synthrad_probe/records.json` | 168 rows | `STATE.md`, `current/synthrad_recovery.md` |
| `out/records/synthrad_probe/split_manifest.json` | the FIT/DEV/TEST split | SynthRAD studies |
| `out/records/synthrad_probe/metric_gate_{soft,bone}.json` | pixel-baseline readings | `STATE.md` §3.5 |
| `out/records/synthrad_probe/run.log` | provenance | — |

**The EOT records are not committed.** `out/eot_*/` is git-ignored, so every EOT number reproduces only
on the machine that ran it. Committing them is the single highest-value fix below.

## 3. What is still wrong

1. **Two reports have no record at all** (`current/REAL_PAIRS_REPORT.md`, `current/NMI_PAIRING_REPORT.md`)
   and three families have only git-ignored records (`current/synthrad_recovery.md`, all EOT reports,
   `components/HELLO_SCAN_REPORT.md`). Their numbers cannot be reproduced from a clone.
2. **No EOT record is committed**, so the newest results are the least reproducible.
3. **Three EOT drivers are incomplete**: `eot_planted.py` and `eot_p1_reference.py` have neither
   output nor report; `eot_edge_fraction.py` has a record (`out/eot_scaling/scaling.json`) but no
   report. P1 in `current/eot/PLAN.md` depends on the first two.
4. **Two entropic-vs-relaxed runs stopped mid-grid** (`out/entropic_vs_relaxed*`); no report.
5. **F6 and F11 are not built**; F1 is skipped (no geometry record). F3/F4 are built but their sources
   are missing or git-ignored, and their captions say so. The other built figures have tracked
   `metadata/<name>.caption.md` + `.csv` under `figures/metadata/`.
6. **`synthrad_probe/records.json` still holds retired arms** (`mask_iou`, `z_only`, `oracle`); nothing
   inside the file marks them as retired.
7. **`STATE.md` is scoped, not stale**: it covers SynthRAD and T1/T2 only and points at
   `current/eot/README.md` for EOT. It is still the best document for SynthRAD/T1-T2 state; do not
   look there for EOT.

## 4. Organisation

```
reports/
├── README.md              # the index: every report once
├── STATE.md  EXPERIMENTS.md  CHANGELOG.md  GLOSSARY.md  INVENTORY.md
├── current/
│   ├── SERVER_TESTS_REPORT.md  REAL_PAIRS_REPORT.md  NMI_PAIRING_REPORT.md
│   ├── synthrad_recovery.md  synthrad_plan_v2.md  E5_SCOPE.md
│   ├── FAUST_PRELIMINARY_REPORT.md  FAUST_CORRESPONDENCE_REPORT.md
│   ├── PAIRING_GATE_REPORT.md  NSR_ARM_REPORT.md
│   ├── hierarchy_warm_start.md
│   └── eot/               # EOT family (formerly "T3")
│       ├── README.md      #   index + P1/P2/P3 status + order of authority
│       ├── PLAN.md        #   the user's binding P1/P2/P3 order
│       ├── eot_gate_b.md  eot_solver_compare.md  eot_scaling_slsqp.md
│       ├── eot_restricted_edges.md  eot_inner_observations.md
├── components/            # one backend / one algorithm each
└── superseded/            # banner required, never cited
```

**Rules that go with it:**

- `README.md` is a pure index: one row per report, no tables of results, no regeneration recipes
  beyond one line.
- Every report states `Status:`, its record path (or says "no record"), its driver where one exists, and `Supersedes` / `superseded by` where a correction applies.
- Every file under `superseded/` carries the banner and the name of its replacement.
- A record a figure needs must be copied to `out/records/` before the figure is built.
- Retiring an arm inside a record means recording the retirement next to the data, not only in prose.

## 5. Remaining actions, in order of value

1. **Commit the EOT records** (`out/eot_*/*.json`, ~0.3 MB total) into `out/records/eot_*/`.
2. **Commit a `records.json` for F3** (or regenerate it) and for `NMI_PAIRING_REPORT.md`.
3. **Write `eot_p1_reference.md` and `eot_edge_fraction.md`**, or mark them "run, not kept" in
   `current/eot/README.md` (already done there) and delete the dead drivers.
4. **Copy F4's records** out of `out/synthrad_v2/` and `out/synthrad_cheap/` into `out/records/`.
5. **Build F6 and F11 or mark them not-built**, and make F3/F4's sources durable (or drop those two
   figures from citable use).
6. **Keep the EOT pointer in `STATE.md` current**; the pointer lives in its 2026-11-05 scope banner.
