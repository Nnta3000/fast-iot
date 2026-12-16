# eight_gaussians_grid — full pure/hybrid drift grid

**Question.** On one shared 8-Gaussians configuration, how do pure drift losses compare with
pMF alone and with the pMF+drift hybrids?

One seed, 5 000 steps, 2-D toy. Not an image-scale claim.

## Protocol

| item | setting |
| --- | --- |
| target | `eight_gaussians`, 4 096 train / 4 096 eval, seed 0 |
| arms | `Drift`, `MeanFlowDrift`, `IntermediateDrift`, `IntermediateMultiDrift`, `pMF`, `pMF+Drift`, `pMF+IntermediateDrift`, `pMF+IntermediateMultiDrift` |
| model | 128-wide, 3-hidden-layer SiLU MLP, `time_features=4`; `GeneratorMLP` for Drift, x-prediction `MeanFlowMLP` otherwise |
| batch / steps | 256 / 5 000 |
| optimizer | Adam `1e-3`, EMA 0.999; no gradient clipping; no warmup |
| weights | pure arms `pmf_weight=0`, drift weight 1; hybrids `pmf_weight=1`, drift weight 1; pMF alone `pmf_weight=1`, no drift |
| pMF sampler | legacy logit-normal `(0.8,0.8)`, `r=t` probability 0.5, else `r=tU`, `min_time=0.05` |
| drift sampler | legacy uniform/conditional: `min_time=0.1`, `(0,1)` mass 0.1, `r=0` mass 0.1; `min_gap=0.05` |
| drift field | Laplacian temperatures `(0.1, 0.5)`; 2 groups of 128, 128 positives per group |
| `Drift` baseline | canonical `DriftTrainer`, `n_pos=256`, same field |
| metrics | energy distance and sliced W2 with target-to-target floors; EMA and raw samples |

`Drift` is the canonical time-free `DriftTrainer`; `MeanFlowDrift` is the pure corner loss on
the same `MeanFlowMLP` used by every other arm. `pMF+Drift` uses the ordinary drifting-paper
loss at \((0,1)\); the other two hybrids use the two-time loss with the corresponding pair
mode. All `MeanFlowMLP` arms share the optimizer, budget, target, model width/depth and drift
field/sampler; `MeanFlowDrift`, `IntermediateDrift` and `IntermediateMultiDrift` therefore
isolate the drift pair mode.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.eight_gaussians_grid.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.eight_gaussians_grid.analyse
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.eight_gaussians_grid.plot_evolution
```

Outputs are under `experiments/out/one_step/eight_gaussians_grid/` (git-ignored):
`records.json`, `samples_{arm}.npz`, `snapshots_{arm}.npz`, `evolution.json`, `run.log`,
the PNG, CSV and caption.

## Evolution

The grid run logs the loss every 250 steps and saves EMA snapshots at steps 0, 1 000, 2 500 and
5 000. `plot_evolution` writes:

- `eight_gaussians_grid_evolution.png`: total loss, energy distance and sliced W2 versus step,
  all log scale, with the target-to-target floors as dashed lines;
- `eight_gaussians_grid_evolution.csv`: long-format plotted points (`arm, metric, step, value`);
- `eight_gaussians_grid_evolution_caption.md`.

The final values above reproduce the previous grid run exactly.

## Results

One seed, 5 000 steps, 128×3 SiLU MLP, batch 256, Adam `1e-3`; pure arms `pmf_weight=0`,
hybrids `pmf_weight=1`; drift weight 1 everywhere.

| arm | energy EMA | energy raw | energy floor | sliced W2 EMA | W2 floor | pMF window | drift window | final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Drift | **0.00528** | **0.00711** | 0.00120 | 0.14334 | 0.09619 | 0 | 0.00178 | 0.00369 |
| MeanFlowDrift | 0.00655 | 0.00637 | 0.00120 | **0.12963** | 0.09619 | 0 | 0.00106 | 0.00117 |
| IntermediateDrift | 0.01021 | 0.01042 | 0.00120 | 0.15818 | 0.09619 | 0 | 0.00083 | 0.00053 |
| IntermediateMultiDrift | 0.01411 | 0.01458 | 0.00120 | 0.15779 | 0.09619 | 0 | 0.00133 | 0.00138 |
| pMF | 0.38887 | 0.39312 | 0.00120 | 0.68218 | 0.09619 | 2.9796 | 0 | 2.92011 |
| pMF+Drift | 0.01257 | 0.01284 | 0.00120 | 0.14569 | 0.09619 | 2.7875 | 0.00141 | 3.14007 |
| pMF+IntermediateDrift | 0.02213 | 0.01884 | 0.00120 | 0.17075 | 0.09619 | 2.9617 | 0.00150 | 3.20413 |
| pMF+IntermediateMultiDrift | 0.03532 | 0.04510 | 0.00120 | 0.20330 | 0.09619 | 3.0039 | 0.00211 | 3.01100 |

Reference: the earlier pMF-only run at Adam `1e-4` on the same target
(`mean_flow_toys/README.md`) had energy `0.08602` and sliced W2 `0.51161`.

## Reading

1. **Pure drift losses beat their pMF hybrids at the same parameters.** MeanFlowDrift `0.00655`
   vs pMF+Drift `0.01257`; IntermediateDrift `0.01021` vs pMF+IntermediateDrift `0.02213`;
   IntermediateMultiDrift `0.01411` vs pMF+IntermediateMultiDrift `0.03532`. Adding pMF does not
   help on this configuration.
2. **The same-network pure ranking is MeanFlowDrift < IntermediateDrift < IntermediateMultiDrift
   on energy.** Sliced W2 puts MeanFlowDrift ahead (`0.12963` vs `0.15818` and `0.15779`).
3. **Canonical Drift vs MeanFlowDrift:** canonical Drift has slightly lower energy (`0.00528`
   vs `0.00655`), while MeanFlowDrift has lower sliced W2 (`0.12963` vs `0.14334`). This is not a
   pure architecture-only comparison because the canonical `DriftTrainer` still uses its
   single-batch, unscaled field estimator.
4. **pMF alone is poor at `1e-3`.** Energy `0.38887` is much worse than the old `1e-4` pMF result
   (`0.08602`); the pMF loss is not stable/underfit at the pure-drift learning rate.
5. **Hybrids still dramatically improve pMF alone**, but most of the benefit comes from the drift
   term rather than from pMF.
6. **Visual:** Drift has the cleanest eight modes; the intermediate arms connect them with a
   ring-like band; pMF alone is a broad blob; hybrids are diffuse versions of their pure drift
   counterparts.

## Caveats

- One seed and 5 000 steps; no error bars.
- `1e-3` is the drifting-paper learning rate; pMF is known to prefer `1e-4` in this repo.
- `Drift` uses the time-free `DriftTrainer`/`GeneratorMLP`, while the other arms use the
  time-conditioned `MeanFlowMLP`; width/depth and budget match, architecture and field grouping
  do not.
- This is a 2-D toy only; no learned encoder.
