# cost_steps — is one cost/plan update per flow step enough?

The 2-D learned-cost loop updates the cost parameters once per flow-matching step, then trains the flow on a
plan sampled from that cost. This study asks whether one update is sufficient: at each flow step it performs
`S = 1, 2, 5, 10` cost-optimizer steps on the same EMA error matrix, recomputes the plan from the updated
cost, and trains the flow on it. It also runs matched-effective-learning-rate arms (`S=5` at `lr/5`, `S=10`
at `lr/10`), so a gain from more steps is not confused with a gain from a larger effective step.

**Scope.** MAC proper has no inner cost optimizer: its plan is a one-shot Sinkhorn/EMD solve from the current
model, and 300 Sinkhorn iterations are already converged. The meaningful MAC analogue is plan reuse, not more
inner cost steps. This study therefore uses the 2-D learned-cost loop, where more cost steps change the plan.
It is one seed and exploratory; no performance credit is claimed.

## Protocol

- Instances: `checkerboard4`, `gaussians25`; width `16`; seed `0`; `10,000` flow steps.
- Cost: full 2-D Mahalanobis, penalty `1e-2`, 50 unrolled Sinkhorn iterations, plan pool `128`, batch `256`.
- Arms:
  - fixed LR `1e-3`: `S = 1, 2, 5, 10`;
  - matched effective LR: `S=5, lr=2e-4` and `S=10, lr=1e-4` (same `S x lr` as the `S=1` baseline).
- The flow step uses the plan recomputed **after** the `S` cost updates. The `S=1` arm therefore uses a
  post-update plan, a small difference from the published one-step loop, which samples the pre-update plan.
- Metrics: NFE 1/2/4/8/32 in-support, coverage, exact W2, sliced W2, straightness; plan entropy, drift,
  distinct partners.
- Fixed before the run: a gain is interesting only if the NFE-4 primary metric improves by more than `0.05`
  absolute, and the exact W2 does not worsen by more than `0.05`; the matched-LR arm must show it. With one
  seed this is a screen, not a credited result.

## Run

```bash
# 50-step smoke, one arm
python -m experiments.studies.flow_matching_headroom.cost_steps.run --smoke

# full grid; resumable per run, completed records are skipped
python -m experiments.studies.flow_matching_headroom.cost_steps.run --resume

# durable table and figure
python -m experiments.studies.flow_matching_headroom.cost_steps.analyse
```

Raw records and the run log go to `experiments/out/flow_matching_headroom/cost_steps/`. The committed
`summary.csv` and `SUMMARY.md` are generated from those records; the PNG is regenerable under
`experiments/figures/out/`, with caption and one-row-per-point CSV in `experiments/figures/metadata/`.

## Scope and limits

- One seed, width 16; the effect may differ at width 64 or on other targets.
- The `S=1` arm is a re-run with the post-update plan; it is not byte-identical to the old `learned_cost_maha`
  arm, which sampled the pre-update plan.
- The 2-D `level0_section4` MAC sign fix is in place; the old 2-D MAC/learned-cost rows are invalid and are
  marked as such in `LEVEL0_SECTION4_REPORT.md`.
- Not run: CIFAR inner steps, plan reuse, or a multi-seed confirmation.
