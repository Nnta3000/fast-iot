# flow_matching_headroom — is there coupling headroom beyond squared-Euclidean OT?

**Status: Stage 0 code + Stage 1 server script (2026-11-24).** This is a **headroom test only**. No inverse-OT, cost
learning or HELLO-based learning is implemented or claimed. The question: for plain flow matching trained with a
coupling of noise and data, does a coupling that uses the model's own behaviour improve few-step quality enough, at
equal training cost, to justify learning a cost with inverse OT later?


## Slide figures (Level 0 Section 4)

Three slide-ready figures are built from the saved CSVs only — no training and no resampling:

```bash
python -m experiments.studies.flow_matching_headroom.level0_slides
```

- **F1 trade-off** — change in exact W2 against change in the primary metric at NFE 4; the "improves both"
  quadrant is empty.
- **F2 NFE curves** — primary metric and exact W2 against NFE (1–32), NFE 4 marked.
- **F3 artefacts** — checkerboard4 w16 sample strip at NFE 1/2/4/8 for four arms, redrawn from the saved
  per-point coordinates.

PNG and PDF land in `experiments/out/flow_matching_headroom/section4_slides/`; captions and the exact numbers
behind each figure are committed in `slides/`. F3's per-point coordinates are tracked in
`slides/S4F3_coordinates_checkerboard4_w16.csv`; if that file is ever missing, `--regenerate-coordinates`
re-samples it from the saved checkpoints (inference only, no training).

## Visuals: the plans and the clouds

Two scripts make the coupling visible; neither trains anything new.

```bash
# the pairings themselves: independent vs batch OT vs global OT, same noise and data points
python -m experiments.studies.flow_matching_headroom.visuals --mode plans

# one GIF per arm (start / middle / end also available as a static sheet)
python -m experiments.studies.flow_matching_headroom.visuals --mode animate --nfe 10
python -m experiments.studies.flow_matching_headroom.visuals --mode sheet --nfe 10
```

The plans are **not stored** by training (they are recomputed every step), so `plans` recomputes them from the same
code path and labels the figure as such. Annotations are the crossing count, the mean squared displacement and the
batch-OT cost excess over the global pairing. The animations use one noise seed for every arm, so the four GIFs are
directly comparable.

`custom_couplings.py` trains the same flow on deliberately different pairings — random, batch OT, a 45° mode
rotation and an antipodal swap — so the effect of the plan is visible rather than inferred. It is a visual experiment
only and writes nothing to the tables.

`eval_mac.py` evaluates the surviving `mac_full` toy checkpoints (training wrote checkpoints but no records) and
writes `experiments/out/flow_matching_headroom/stage0_mac_eval/records.json`, which `analyse.py` merges
automatically.

## Level 0 gate — frozen 2-D protocol (2026-11-30)

The new gate is separate from the Stage 0 toys. It uses three new 2-D targets (`checkerboard4`, `gaussians25`,
`pinwheel5`), widths 16/64, five paired seeds and four gate arms (`independent`, exact `w2`, `w2_pool`, `reflow`).
The exact protocol and gate rule are in `LEVEL0_PROTOCOL.md`; the implementation is `level0_gate.py`; the completed
gate table and verdict are in `LEVEL0_GATE_REPORT.md` (**no instance passed; Section 4 was not run**).

```bash
# run / resume the gate; completed runs are skipped and unfinished runs resume from state.pt
python -m experiments.studies.flow_matching_headroom.level0_gate --run
python -m experiments.studies.flow_matching_headroom.level0_gate --analyse
python -m experiments.studies.flow_matching_headroom.level0_report
```

Every `(target, width, seed, arm)` writes its own `records.json` and `done.json`; training saves `state.pt` every
1,000 steps. Killing the process loses at most one save interval, not the whole gate. Outputs are under
`experiments/out/flow_matching_headroom/level0_gate/`.

The **2026-12-01 amendment** reclassifies the gate as inconclusive for MAC/learned costs and runs Section 4 on the
same six instances with structural metrics. The report is `LEVEL0_GATE_REPORT.md`; the protocol is
`LEVEL0_PROTOCOL.md`.

```bash
python -m experiments.studies.flow_matching_headroom.level0_section4 --run
python -m experiments.studies.flow_matching_headroom.level0_section4_report
python -m experiments.studies.flow_matching_headroom.level0_section4_plots
```

Section 4 outputs are under `experiments/out/flow_matching_headroom/level0_section4/`; the same per-run
`done.json`/`state.pt` resume discipline applies. The completed frozen verdict, EXPLORATORY tables, per-region
occupancy and stopping-rule result are in `LEVEL0_SECTION4_REPORT.md`. The study stopped after gaussians25 w64;
pinwheel5 was not trained.

## Stage 0 — toys (minutes)

Targets and protocol are the v2 flow-matching study's: 8-Gaussians and two-moons (10 seeds), mixture d = 8 (5 seeds),
8 192 training points, MLP 2→128→128→2, CFM loss, batch 256, 10 000 steps. The **baselines** (`independent`, `w2_mb`
at B = 256, `global_ot`) come from `experiments/out/records/flow_matching_coupling_v2/eval.json`, paired by seed; they
are not retrained. Metric: sliced W2 (512 projections, 4 096 generated vs a fresh 4 096-point sample) at Euler NFE
1/2/5/10, with the v2 floor, plus straightness.

| arm | coupling | extra cost |
| --- | --- | --- |
| `mac_full` | 32-step independent warm-up; then the **current EMA model**'s error at `t∈{0,1}` on a fresh 256-pool (two forward passes; the error matrix is two squared distances), Sinkhorn with `reg = 0.5` | 2 extra forwards per step + Sinkhorn 256² |
| `teacher_routed_ot` | teacher = independent arm (10 000 steps); bank of 10× the data (81 920 noise points) with 20-step Euler endpoints; pool of 256 noise from the bank and 256 real points; **exact POT** on `‖T(x0)−x1‖²` | teacher 10 000 steps + bank + one POT 256² per step |
| `reflow_ref` | independent teacher, then CFM on `(x0, T(x0))`; no OT (reference) | teacher 10 000 steps + bank |

The teacher bank is the one fixed noise set in the design, as specified; every other arm draws fresh noise each step.

```bash
# local, one GPU, through the local launcher (memory check, no silent retry)
experiments/scripts/run_job.sh --name headroom_toys --budget-gb 2 -- \
  python -u -m experiments.studies.flow_matching_headroom.toys --steps 10000 --tag stage0
# server, one job per arm, assigned to idle GPUs by the usual queue
experiments/scripts/gpu_queue.sh experiments/studies/flow_matching_headroom/jobs_toys.txt
# table + decision (merges every stage0* tag)
python -m experiments.studies.flow_matching_headroom.analyse --stage toys
```

The queue writes per-job logs and `summary.tsv` under `experiments/out/queue/<timestamp>/`, pins
`CUDA_VISIBLE_DEVICES`, and only uses a GPU with < 1 GiB used and < 20 % utilisation (so it would wait,
correctly, while another service holds the card). Run `python -m experiments.harness.preflight --need-gpu`
first on a fresh server.

Measured cost estimate at 10 000 steps: `mac_full` ≈ 50–100 s per seed, `teacher_routed_ot` ≈ 60–90 s per seed
(teacher + bank + 10 000 POT plans), `reflow_ref` ≈ 10 s per seed; 25 runs per arm (10+10+5) → about **50–80 min**
wall, < 1 GiB GPU.

## Stage 1 — CIFAR-10 (server script)

Unconditional CIFAR-10: conditioning interacts badly with a global coupling, so it is deliberately absent. A small
DiT (default 256 wide, 6 blocks, patch 4, ~5M parameters) with the same CFM loss and the arms above; `teacher` is
optional because a 10× bank of 500k noise images is 6 GiB in fp32. Evaluation: Euler NFE 2/4/8/32, FID on 10 000
generated images against a 40 000-image training reference, with floors from a held-out 10 000-image real subset and
the CIFAR-10 test set; straightness reported per arm.

```bash
python -m pip install -q pytorch-fid        # FID only; the Inception weights download on first use
experiments/scripts/gpu_queue.sh --parallel --jobs 3 \
  experiments/studies/flow_matching_headroom/jobs_cifar.txt
python -m experiments.studies.flow_matching_headroom.analyse --stage cifar
```

One job per arm in `jobs_cifar.txt`, so the queue can put `independent`, `w2_mb` and `mac_full` on
different GPUs; the analysis merges every `cifar*` tag. `--smoke` runs four steps and skips FID, so
the time per step can be measured before the full run. The training/eval script is
`experiments/studies/flow_matching_headroom/cifar.py`; records land in
`experiments/out/flow_matching_headroom/cifar_<arm>/records.json`, and the FID image folders in
`experiments/out/flow_matching_headroom/cifar_images/` (git-ignored).

**Cost.** On a 4060-class card, 50k steps at batch 128 for a 5M-parameter DiT is roughly 2–3 h per run; 3 seeds × 3
arms ≈ 18–27 h, plus FID. On an A100/H100 it is roughly 20–40 min per run. The reference values (Lin et al.) are
class-conditional, 200 epochs, batch 256; absolute FIDs here will differ, and only relative arm differences at equal
steps are read.

## Decision rule (fixed before running)

- Stage 0: headroom at NFE 1–2 only if the better of `mac_full` / `teacher_routed_ot` beats `w2_mb` by more than
  2 standard errors, paired by seed; otherwise "no headroom at this scale", no tuning.
- Stage 1: headroom at NFE 4 if the better of `mac_full` / `teacher_routed_ot` beats the best `w2_mb` by more than
  `max(1.0 FID, 2 × seed sd)`, paired, in at least 2 of 3 seeds. Otherwise report "no headroom at this scale".
- Both equal-steps and equal-compute comparisons are reported, including the extra network evaluations and the teacher
  bank construction.

## Environment (measured 2026-11-24)

RTX 4060 Laptop, 8 188 MiB, 7 011 MiB free after the owner's Docker service was stopped; 15 GiB RAM (6 available);
32 GB disk; torch 2.14.1+cu130, torchvision, POT available; **no FID package and no cached Inception weights**, both
downloadable (PyPI and Hugging Face reachable). Install `pytorch-fid` once before Stage 1:
`python -m pip install pytorch-fid`. The queue (`experiments/scripts/gpu_queue.sh`) is the server
launcher; `experiments/scripts/run_job.sh` is the local one. Do not add launchers to the
repository-root `scripts/`, which belongs to HELLO-OT.

## Phase A/B/C/D pre-registered rules (2026-11-27)

These are fixed before the phase runs. Nothing below changes the model, loss, optimiser, 50 000 steps, batch 128,
seeds 0/1/2 or the FID protocol. The threshold at NFE 4 is always `T = max(1.0 FID, 2 × sd of the paired differences)`,
and a win is a FID decrease larger than `T`, paired by seed.

**Phase A — housekeeping (no GPU hours).** `analyse.py` must filter `config["steps"]`; the Stage 0 table must use the
v2 **10 000-step** baselines. The CIFAR analysis must ignore records whose `steps` is not 50 000 (in particular the
4-step smoke). A test must guard the budget filter. The stale smoke must be removed or ignored on `im2`. The queue
typo must be corrected. Sample grids (64 per arm, same noise, NFE 4/32, seed 0) go under
`experiments/out/flow_matching_headroom/cifar_grids/`. Equal-compute accounting uses `train_seconds`,
`coupling_seconds`, `teacher_seconds`, `bank_seconds` from the records.

**Phase B — why is MAC worse?** Add `w2_sinkhorn` (plain Euclidean cost, exactly the same Sinkhorn, `--mac-reg-rel`
0.1, and row-wise sampling as `mac_full`; no EMA and no warm-up) and `mac_exact` (same MAC cost and EMA 0.999,
390-step warm-up, exact EMD instead of Sinkhorn). Run each for seeds 0/1/2, 50k steps. At NFE 4:
- If `|w2_sinkhorn − mac_full| < T`, the soft plan explains MAC's loss, not the model-aligned cost.
- If `w2_sinkhorn` beats `mac_full` by more than `T` in at least 2/3 seeds, the cost hurts.
- If `mac_exact` beats `w2_mb` by more than `T` in at least 2/3 seeds, the model-aligned cost has headroom.
- If `mac_exact` is within `T`, it neither helps nor hurts; if worse by more than `T` in at least 2/3 seeds, it hurts.
Optional only with spare time: `mac_full` at `--mac-reg-rel 0.03` and `0.3`, one seed, as a sensitivity note; the
pre-registered setting remains 0.1.

**Phase C — best-informed pairing.** Use the existing 50k `independent_s{0,1,2}_t50000.pt` EMA weights as the teacher
via `--teacher-ckpt`; build the chunked float16 bank (factor 10, 20 Euler steps); record the teacher's original
`train_seconds` from the checkpoint metrics as `teacher_seconds` and the bank time as `bank_seconds`. Run
`teacher_routed_ot` and `reflow_ref`, seeds 0/1/2, 50k steps. At NFE 4, `teacher_routed_ot` beats `w2_mb` by more
than `T` in at least 2/3 seeds ⇒ headroom for a better-informed pairing; otherwise **no headroom at this scale**.
Also state whether it wins at equal total compute (`teacher_seconds + bank_seconds + train_seconds`); `reflow_ref`
is a reference only.

**Phase D — larger OT pools.** Add `--pool` to `w2_mb`: draw `pool` noise points and `pool` real images each step,
solve exact OT on the pool, train on 128 of the resulting pairs. Existing pool 128 records are the baseline. Measure
seconds per step at pool 512 and 1024 on the A100 before launching: if a 50k-step run would exceed **~2 hours**,
stop and report the timing. If acceptable, run both pools for seeds 0/1/2 at 50k steps. At NFE 4, pool 1024 beating
pool 128 by more than `T` in at least 2/3 seeds ⇒ pool size matters on CIFAR; otherwise **no evidence that pool size
matters here**. Do not attempt a global 50k × 50k POT plan; write the one-page memory/time note instead, including
the fixed-noise control required by the toy study.

**Scope.** Every result here is a coupling screen. It is not evidence about inverse OT, learned costs, HELLO, or a
large-scale solver. Null results are reported as nulls, without tuning or extra runs to rescue them.

## Part B — large-pool W2 (approved 2026-11-30)

This is the follow-up pool-size experiment. The approved choices are:

- large pools use the **Sinkhorn** plan with **one sampled partner per row** (partners may repeat; the distinct
  fraction is recorded); exact EMD is used only for the P=512 exact-vs-Sinkhorn check and remains a permutation;
- the **P=128 Sinkhorn** arm (`w2_sinkhorn`) is the solver-consistent baseline; exact P=128 `w2_mb` is an external
  reference;
- one plan is reused for `P/128` steps, taking each row once; the real pool is drawn **without replacement within
  each plan** (the 50k stream is reshuffled when exhausted), with flips fixed for that plan; a **P=128 reuse=64**
  job is the plan-reuse control;
- the P=512 exact check is a **full 50k, 3-seed** arm, not a plan-only diagnostic;
- the queue is limited to **2 GPUs** (`gpu_queue.sh --parallel --jobs 2`).

Arms are `pool_w2_sinkhorn` and `pool_w2_exact`. Records carry `pool`, `pool_reuse`, `pool_solver`,
`pool_plan_seconds`, `pool_plans`, `pool_distinct`, peak GPU memory, and the usual train/FID fields. The decision
rule at NFE4 is fixed: pool size matters only if P=8192 is below the P=128 Sinkhorn baseline by more than
`max(1.0, 2 × sd of paired per-seed differences)` in at least 2/3 seeds, and the seed mean decreases monotonically
with P. Otherwise report “no pool-size effect at this scale”. No regularisation tuning; 0.1 is used throughout.

Jobs: `jobs_cifar_part_b.txt`.

**Measured plan cost (2026-11-30, RTX 4060, random 32×32 costs, 60 Sinkhorn iterations to tolerance 1e-3).**
`P=512` 0.03 s/plan, `P=2048` 0.32 s/plan, `P=8192` **5.0 s/plan** (gram 2.0 + Sinkhorn 3.0), peak **3.26 GiB** at
`P=8192`. At `P=8192` the 782 plans cost about 65 min; the existing A100 records give 29 min of training per seed, so
a P=8192 seed is about **1–1.5 h**, not the 14 h obtained by scaling the P=128 per-step coupling time (that time is
launch-bound). The 4060 is slower than the A100; use these as conservative planning numbers. All 15 jobs on two
GPUs should fit in roughly **6 h** wall, with P=8192 dominating.

## Learned-cost battery (2026-12)

**Question.** Under the same plan-weighted MAC-error rule as Level 0 Section 4, does a learned metric cost beat
squared Euclidean and its own permuted-error control? This is a cost-hypothesis screen, not inverse-OT regret: there
is no observed target plan and no `OT_c(pi_hat)` term.

**2-D (Section 4).** Three families, each initialised exactly at squared Euclidean, with penalties `1e-3` and
`1e-2` and a permuted-error control at each penalty:

- `diag`: `sum_k exp(u_k)(z_k-x_k)^2`;
- `maha`: `(z-x)^T L L^T (z-x)` with `L=I` at initialisation;
- `rbf`: `||z-x||^2 + alpha(1-exp(-0.5 sum_k (z_k-x_k)^2/l_k^2))` with `alpha=0` at initialisation.

The grid is checkerboard4 + gaussians25, widths 16/64, seeds 0–4. Only the twelve new arms are queued; the old
arms and the `independent`/`w2`/`w2_pool` baselines are read from the existing local Section 4 tree, so copy
`experiments/out/flow_matching_headroom/{level0_gate,level0_section4}` to the server before starting. Jobs:
`jobs_section4_learned_costs.txt`.

**CIFAR-10.** Three families on the 50k, batch-128, seeds 0–2 Stage 1 recipe, penalty `1e-2`, with a
permuted-error control for each:

- `learned_diag`: per-pixel diagonal weights (3,072 parameters);
- `learned_maha`: `W=(I+P V)(I+P V)^T`, a rank-8 PSD update in a fixed random pixel subspace;
- `learned_maha_pool`: `||z-x||^2 + ||q(I+U)||^2 - ||q||^2` on 8×8 average-pooled differences `q`, a full
  192×192 Mahalanobis residual.

All three start exactly at W2. The important implementation detail is the **linear** residual `I+U` (or `I+PV`):
a zero-initialised squared residual `||dU||^2` has zero gradient at `U=0` and would never learn. RBF is not run on
CIFAR pixels because squared distances are ~10³ there, so `exp(-d^2/2)` underflows and the kernel is constant; the
2-D RBF arm is the non-quadratic test. Jobs: `jobs_cifar_learned_costs.txt`.

> **Correction 2026-12-10 — the first server runs are invalid.** The 2026-12-09 queues ran at commit `a48feed`.
> The 2-D battery used the wrong `t=1` MAC sign (`x0 - (v(x1,1)-x1)`); its 240 runs are invalid. The CIFAR battery
> used the `@torch.no_grad` `cifar._sinkhorn_log` for the cost loss, so every cost stayed at its identity
> (`plan_drift=0`, identical plans across all arms and seeds); its FIDs are a W2-Sinkhorn replicate, not a
> learned-cost result. The 2-D fix is `79e13cf`; the CIFAR script now uses a differentiable Sinkhorn and a
> zero-drift guard. Both batteries must be rerun.

```bash
# 2-D: 100-step profile, then the twelve-arm queue
python -m experiments.studies.flow_matching_headroom.level0_section4 --profile \
  --targets gaussians25 --widths 16 --seeds 0 \
  --arms learned_cost_diag_128_p1e-3 learned_cost_diag_128_p1e-2 \
         learned_cost_maha_128_p1e-3 learned_cost_maha_128_p1e-2 \
         learned_cost_rbf_128_p1e-3 learned_cost_rbf_128_p1e-2 \
         learned_cost_diag_control_128_p1e-3 learned_cost_diag_control_128_p1e-2 \
         learned_cost_maha_control_128_p1e-3 learned_cost_maha_control_128_p1e-2 \
         learned_cost_rbf_control_128_p1e-3 learned_cost_rbf_control_128_p1e-2
experiments/scripts/gpu_queue.sh --parallel --jobs 2 \
  experiments/studies/flow_matching_headroom/jobs_section4_learned_costs.txt

# CIFAR: 4-step smoke, then the six-arm queue
python -m experiments.studies.flow_matching_headroom.cifar_learned --smoke \
  --arms learned_diag learned_maha learned_maha_pool \
         learned_diag_control learned_maha_control learned_maha_pool_control --penalties 1e-2
experiments/scripts/gpu_queue.sh --parallel --jobs 2 \
  experiments/studies/flow_matching_headroom/jobs_cifar_learned_costs.txt

# analysis
python -m experiments.studies.flow_matching_headroom.level0_section4_report
python -m experiments.studies.flow_matching_headroom.level0_section4_plots
python -m experiments.studies.flow_matching_headroom.analyse --stage cifar
```

**Cost.** The 2-D grid is 240 runs, roughly 4–6 h wall on two GPUs. The CIFAR grid is 18 50k runs; at the A100
Stage 1 time plus the per-step Sinkhorn, expect about 30–40 min per seed and 5–7 h wall on two GPUs. Peak CIFAR
memory should stay near the Stage 1 4.3 GiB because the learned costs add only 128×128 matrices and small feature
transforms.

## MAC time-integration diagnostic (2026-12)

**Question.** The paper’s MAC cost uses the two endpoints `t=0,1` of the interpolation. Does a K-point trapezoid
integral change the coupling for a fixed 2-D `mac_full` checkpoint? This is a plan diagnostic, not a training run.

```bash
python -m experiments.studies.flow_matching_headroom.mac_time.run
python -m experiments.studies.flow_matching_headroom.mac_time.analyse
```

The study lives in `mac_time/` (README, driver, analysis); raw records go to
`experiments/out/flow_matching_headroom/mac_time/`, and the committed table is `mac_time/SUMMARY.md`.

## Inner cost steps (2026-12)

**Question.** The 2-D learned-cost loop updates the cost once per flow step. Is one update sufficient, or do
`S = 2, 5, 10` inner cost steps change the NFE-4 metrics? Matched-effective-LR arms (`S=5` at `lr/5`, `S=10` at
`lr/10`) separate the number of steps from a larger effective step. MAC proper has no inner cost optimizer; the
MAC analogue is plan reuse, not more cost steps.

```bash
python -m experiments.studies.flow_matching_headroom.cost_steps.run --smoke
python -m experiments.studies.flow_matching_headroom.cost_steps.run --resume
python -m experiments.studies.flow_matching_headroom.cost_steps.analyse
```

The study lives in `cost_steps/`; raw records go to `experiments/out/flow_matching_headroom/cost_steps/`, and
the committed table is `cost_steps/SUMMARY.md`.

## What is not tested

No inverse OT, no HELLO, no CIFAR at the reference scale, no conditional CIFAR, no FFHQ, no state of the art. The
learned-cost battery is plan-weighted MAC-error learning, not the entropic inverse-OT estimator; it does not fit a
cost to an observed plan. The MAC time diagnostic is a 2-D, one-seed plan comparison on a fixed pool, not a
performance claim. Stage 1 is a headroom screen, not a benchmark.
