# MAC time-integration diagnostic

**Status: 2026-12-09.** Read from `experiments/out/flow_matching_headroom/mac_time/records.json`; no training. Commit `79e13cf`.

## Question

The paper replaces the time expectation in the MAC cost with a two-point average at `t=0` and `t=1`. For a fixed 2-D `mac_full` checkpoint, does a K-point trapezoid integral change the coupling?

## Protocol

- instances: `checkerboard4, gaussians25`; widths: `[16, 64]`; seed: `0`; fixed pool: `128`.
- cost: `B x B` MAC error on uniform trapezoid nodes `K = 2, 4, 8, 16`; `K=2` is the endpoint average.
- plans: Sinkhorn with `reg = 0.1`, 300 iterations (the `mac_full` setting) and exact EMD.
- reference: the `K=16` plan of the same solver; `top1` and `TV` are measured against it.
- `E[W2]`: the exact squared-Euclidean W2 cost under the plan; `sampled MSD` and `distinct` are from five fixed-seed samples of the plan.

## K=2 versus K=16

| instance | width | solver | TV | top-1 | E[W2] K=2 | E[W2] K=16 | dW2 | MSD K=2 | MSD K=16 | material |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| checkerboard4 | 16 | emd | 0.2891 | 0.711 | 0.4084 | 0.4101 | -0.0017 | 0.4084 | 0.4101 | yes |
| checkerboard4 | 16 | sinkhorn | 0.0488 | 0.883 | 0.6023 | 0.6239 | -0.0216 | 0.6366 | 0.6244 | no |
| checkerboard4 | 64 | emd | 0.0234 | 0.977 | 0.4077 | 0.4077 | -0.0000 | 0.4077 | 0.4077 | no |
| checkerboard4 | 64 | sinkhorn | 0.0426 | 0.875 | 0.6014 | 0.6213 | -0.0199 | 0.6289 | 0.6152 | no |
| gaussians25 | 16 | emd | 0.1406 | 0.859 | 0.7570 | 0.7549 | +0.0022 | 0.7570 | 0.7549 | yes |
| gaussians25 | 16 | sinkhorn | 0.0443 | 0.914 | 0.9718 | 1.0018 | -0.0300 | 0.9429 | 1.0270 | no |
| gaussians25 | 64 | emd | 0.1641 | 0.836 | 0.7586 | 0.7594 | -0.0008 | 0.7586 | 0.7594 | yes |
| gaussians25 | 64 | sinkhorn | 0.0694 | 0.867 | 0.9840 | 1.0020 | -0.0179 | 0.9798 | 1.0288 | yes |

## Measurement

- maximum `K=2` total variation against `K=16`: **0.2891**.
- minimum `K=2` top-1 agreement against `K=16`: **0.711**.
- the pre-set material-difference rule (`top-1 < 0.8` or `TV > 0.05`) fires for **4/8** (instance, width, solver) cells.

By solver:

| solver | max TV | min top-1 | material cells |
| --- | ---: | ---: | ---: |
| emd | 0.2891 | 0.711 | 3/4 |
| sinkhorn | 0.0694 | 0.867 | 1/4 |

**Hypothesis (untested).** The endpoint average may still be adequate for training even where the plan differs; the next step is a short 2-D training run with the K-point cost, not a performance claim from this table.

## Full table

All rows are in `experiments/studies/flow_matching_headroom/mac_time/summary.csv`; the raw records are in `experiments/out/flow_matching_headroom/mac_time/records.json`.

## Figure

`experiments/figures/out/MacTime_plan_convergence.png`; caption and one-row-per-point CSV in `experiments/figures/metadata`.

