# mac_time — does the two-endpoint MAC cost change the coupling?

The paper replaces the time expectation in the MAC cost with a two-point average at `t=0` and `t=1`. This study
asks a narrow question: for a **fixed** 2-D `mac_full` checkpoint and a fixed pool, does a `K`-point trapezoid
integral select a different coupling than the endpoint average? It does not train and makes no performance claim.
The `K=2` plan is the paper’s cost; `K=16` is the reference; Sinkhorn (`reg=0.1`, 300 iterations) and exact EMD
are both reported.

## Protocol

- Instances: `checkerboard4`, `gaussians25`; widths `16`, `64`; seed `0`.
- Checkpoints: the evaluation EMA of a 10,000-step `mac_full` run from `level0_section4`.
- Fixed pool: `B=128` points from the same stream as the Section 4 run (`step=0`).
- Cost: `B x B` MAC error on uniform trapezoid nodes `K = 2, 4, 8, 16`; `K=2` is the endpoint average.
  At intermediate `t`, `x_t=(1-t)x0+t x1` depends on both sides, so each node needs `B^2` forward passes,
  not two Gram matrices.
- Plans: the `mac_full` Sinkhorn plan and exact EMD; `K=16` is the reference for `top-1` agreement and
  total variation. `E[W2]`, sampled MSD, distinct partners and exact-W2 agreement are recorded.
- Material-difference rule, fixed before the run: `top-1 < 0.8` or `TV > 0.05` at `K=2`. It is a diagnostic
  flag, not a training verdict.

## Run

```bash
# precondition: train the four mac_full checkpoints (about 3 min on the 4060)
python -m experiments.studies.flow_matching_headroom.level0_section4 --run \
  --targets checkerboard4 gaussians25 --widths 16 64 --seeds 0 --arms mac_full

# cost/plan diagnostic: no training
python -m experiments.studies.flow_matching_headroom.mac_time.run

# durable table + figure
python -m experiments.studies.flow_matching_headroom.mac_time.analyse
```

Raw records and the run log go to `experiments/out/flow_matching_headroom/mac_time/`. The committed
`summary.csv` and `SUMMARY.md` are generated from those records; the PNG is regenerable under
`experiments/out/flow_matching_headroom/mac_time/figures/out/`, with caption and one-row-per-point CSV in
`figures/metadata/`.

## Scope

This is a 2-D, one-seed plan diagnostic on a fixed pool. It does not test whether the K-point plan improves
training; if the flag fires, the follow-up is a short 2-D training run with the K-point cost, not a CIFAR run.
The full DataSet/DiT integration is out of scope because `B^2` forwards per time point is prohibitive there.
