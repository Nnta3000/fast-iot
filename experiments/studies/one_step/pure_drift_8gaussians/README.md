# pure_drift_8gaussians — pure drift losses on 8-Gaussians

**Question.** Can the two-time `IntermediateDrift` and `IntermediateMultiDrift` losses train
8-Gaussians **without any pMF term**, and how do they compare with the drifting-paper loss?

This is a one-seed, 5 000-step 2-D toy screen. It is not an image-scale claim.

## Protocol

| item | setting |
| --- | --- |
| target | `eight_gaussians`, native 2-D, 4 096 train / 4 096 eval, seed 0 |
| arms | `Drift` (drifting-paper `DriftTrainer`); `IntermediateDrift` (`r=0`, all `t`); `IntermediateMultiDrift` (all `r<=t`) |
| pMF term | **none**; the two-time arms use `MeanFlowTrainerConfig(pmf_weight=0)` |
| model | 128-wide, 3-hidden-layer SiLU MLP, `time_features=4`; `GeneratorMLP` for Drift and x-prediction `MeanFlowMLP` for the two-time arms |
| batch | 256; Drift uses `n_pos=256`; two-time drift uses 2 groups of 128 with 128 positives per group |
| steps / seed | 5 000, seed 0 |
| optimizer | Adam `1e-3`, EMA 0.999 |
| field | Laplacian kernel, temperatures `(0.1, 0.5)` |
| two-time sampler | legacy uniform/conditional drift sampler: `min_time=0.1`, `(0,1)` mass 0.1, `r=0` mass 0.1 |
| metrics | energy distance and sliced W2 with target-to-target floors; EMA and raw one-step samples |

The `Drift` arm is the time-free `DriftTrainer`; the two-time arms use the shared
`two_time_drift_loss` with no pMF/JVP path.

## Reference pMF result

The existing pMF result on 8-Gaussians (`mean_flow_toys/README.md`) uses the same target, model,
batch, seed, 5 000 steps and Adam `1e-4`, with the legacy pMF sampler:
energy `0.08602` (floor `0.00120`), sliced W2 `0.51161` (floor `0.09619`), final loss `8.9796`.
It is a pMF-only result, not a pure-loss arm; the pure study uses `1e-3`.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.pure_drift_8gaussians.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.pure_drift_8gaussians.analyse
```

Outputs are under `experiments/out/one_step/pure_drift_8gaussians/` (git-ignored):
`records.json`, `samples_{arm}.npz`, `run.log`, `pure_drift_8gaussians.png`, its CSV and caption.

## Results

One seed, 5 000 steps, 128×3 SiLU MLP, batch 256, Adam `1e-3`; no pMF term. Energy and sliced
W2 are against a fresh target sample; the floor is a target-to-target sample.

| arm | energy EMA | energy raw | energy floor | sliced W2 EMA | sliced W2 raw | sliced W2 floor | drift window | final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Drift | **0.00528** | **0.00711** | 0.00120 | **0.14334** | **0.14333** | 0.09619 | 0.00178 | 0.00369 |
| IntermediateDrift | 0.01021 | 0.01042 | 0.00120 | 0.15818 | 0.16574 | 0.09619 | 0.00083 | 0.00053 |
| IntermediateMultiDrift | 0.01411 | 0.01458 | 0.00120 | 0.15779 | 0.15868 | 0.09619 | 0.00133 | 0.00138 |

Reference pMF-only (`mean_flow_toys`, Adam `1e-4`, legacy sampler): energy `0.08602`, sliced W2
`0.51161`, final loss `8.9796`.

## Reading

1. **All three pure losses train.** The one-step samples are far below the pMF-only energy and
   W2; none of the arms collapses to a single mode. `Drift` keeps the eight modes with the
   cleanest separation, while the two intermediate arms connect the modes into a ring-like
   band.
2. **The drifting-paper loss is the best of the three.** `Drift` has the lowest energy
   (`0.00528` vs `0.01021` and `0.01411`) and W2 (`0.14334` vs `0.15818` and `0.15779`).
3. **IntermediateMultiDrift does not beat IntermediateDrift.** Their W2 is nearly tied, but
   `IntermediateMultiDrift` has higher energy (`0.01411` vs `0.01021`); the full `(r,t)` drift
   buys nothing over the `r=0` clean-target drift at this budget.
4. **This mirrors the hybrid ranking.** In the pMF+drift study the corner control also beat
   `IntermediateDrift`, which beat `IntermediateMultiDrift` on energy. Removing pMF did not
   change the ordering.
5. **Learning-rate caveat.** These pure arms use Adam `1e-3` (the drifting-paper setting) while
   the pMF reference used `1e-4`; the comparison against pMF is therefore not a controlled
   equal-lr comparison. Among the three pure arms the optimizer and budget are shared.

## Caveats

- One seed and 5 000 steps; no error bars.
- 2-D toy only; no learned encoder.
- `Drift` uses the standard time-free `DriftTrainer`; the two-time arms use a time-conditioned
  `MeanFlowMLP` with per-group feature scaling. Architecture and field-grouping differences are
  part of the comparison, not controlled away.
- The pMF reference uses Adam `1e-4`; the pure drift arms use `1e-3` (the drifting-paper setting).
