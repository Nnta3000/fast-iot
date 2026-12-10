# Level 0 protocol — coupling headroom gate (frozen 2026-11-30)

**Status: frozen, amended 2026-12-01 after the gate and before any MAC/learned-cost training.** This file records
the protocol used by `level0_gate.py` and the amended Section 4. It is not a claim that any method wins.

## Amendment 2026-12-01

The gate is **not rerun**. Its verdict is reclassified as **inconclusive for MAC and learned costs**, because
sliced W2 at 4,096 samples cannot distinguish blurred blobs from structure, and the gate oracles are geometric
couplings. Section 4 runs on all six instances with these fixed rules:

- Metrics at NFE 1, 2, 4, 8, 32: in-support fraction, mode coverage, exact W2 on 2,048 generated vs 2,048 fresh
  true samples, sliced W2 secondary, each with its real floor/reference.
- Primary metric per target: checkerboard4 = in-support; gaussians25 = mode coverage; pinwheel5 = in-support.
  Exact W2 is the secondary structural metric.
- Informative instances: checkerboard4 w16/w64, gaussians25 w16/w64, pinwheel5 w16. Pinwheel5 w64 is secondary.
- Arms: `independent`, `w2`, `w2_pool`, `mac_topk` (random and W2 base, lambda 0.02/0.08), `mac_full`,
  `learned_cost_128` (linear), `learned_cost_mlp_128`, `learned_cost_control`. Skip the 1024-pool learned-cost arms.
- Learned-cost plan: 128-point pool, 50 unrolled Sinkhorn iterations, relative reg 0.1, Adam lr 1e-3, penalties
  1e-3 and 1e-2, E normalized to zero mean/unit sd; flow batch remains 256 by sampling rows from the plan with
  replacement.
- MAC: k=0.3, lambda 0.02/0.08, one-epoch random warm-up (32 steps); error at t=0 and t=1 with the EMA model under
  stop-gradient; selected pairs have weight 1+lambda.
- Decision: at NFE 4, a method helps if it improves the primary metric over the best of `w2`/`w2_pool` by more than
  max(2 SEM, 0.05 absolute for fractions, 5% relative for W2) in at least 4/5 seeds. A learned cost must also beat
  `learned_cost_control`. No tuning after results.

The original gate rule below is retained for provenance; the amendment supersedes its stop disposition.

## Targets

| name | definition |
| --- | --- |
| `checkerboard4` | uniform on the eight black unit squares of the 4x4 board in `[-2, 2]^2` |
| `gaussians25` | 5x5 equal-weight isotropic Gaussians, centres `{-2,-1,0,1,2}^2`, sigma 0.05 |
| `pinwheel5` | five equal-weight elongated Gaussians at angles `2*pi*k/5`, centre radius 1.25, sigma_par 0.5, sigma_perp 0.05 |

These generators did not exist in the repository before this study; they are new code and are defined in
`level0_gate.py`.

## Level 0 configuration

- 8,192 training points per target; MLP `2 -> width -> width -> 2`, widths **16 and 64**.
- 10,000 steps, batch 256, Adam lr 1e-3, EMA decay 0.999.
- 5 seeds (0-4), paired network initialisation and paired data/noise blocks across arms.
- Euler NFE 1, 2, 4, 8; sliced W2 with 512 projections, 4,096 generated vs a fresh 4,096-point real sample; floor
  from two independent real samples; straightness from the Euler rollout.
- Target and evaluation streams are fixed by seed; the two widths see the same data/noise stream.

## Gate arms

| arm | pairing |
| --- | --- |
| `independent` | random pairs |
| `w2` | exact POT inside the 256-point batch |
| `w2_pool` | 1024-point GPU log-domain Sinkhorn plan, relative reg 0.1; rows partitioned into four 256-point steps and used once; columns sampled one per row and may repeat |
| `reflow` | reference: independent teacher, 10x bank, 20 Euler endpoints, student on `(x0, T(x0))` |

`w2_pool` is named as a row-once/column-repeating arm; the distinct-partner fraction is recorded.

## Gate rule

At **NFE 2**, an instance `(target, width)` passes only if both hold:

1. the median over seeds of `min(w2, w2_pool)` is **strictly above 3x the metric floor**;
2. `w2_pool` or `reflow` beats `w2` by more than
   `max(2 * SEM of paired per-seed differences, 5% of the mean w2 value)` in at least **4 of 5 seeds**.

The gate is evaluated separately per width. NFE 1 and 4 are reported as secondary; they do not change the gate.
If no instance passes, Level 0 stops and no MAC/learned-cost arm is trained.

## Resumability

Every completed `(target, width, seed, arm)` writes its own `records.json` and `done.json`; a rerun skips it.
Training writes `state.pt` every 1,000 steps (and at phase boundaries); reflow writes teacher, bank and student
states separately. A killed process therefore loses at most one save interval, and rerunning the same command
resumes from the last state. The gate log is `experiments/out/flow_matching_headroom/level0_gate/gate.log`.

## What is not run

- Section 4 arms (`mac_topk`, `mac_full`, `learned_cost`, controls) are not trained until the gate passes.
- Level 1 (MNIST) and Level 2 (class-conditional Shortcut Models) are not started.
- No CIFAR, HELLO, inverse-OT or SOTA claim is made from Level 0.
