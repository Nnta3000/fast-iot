# multistep_8gaussians — composing a pure IntermediateMultiDrift model

**Question.** Does a pure `IntermediateMultiDrift` model benefit from multi-step composition on
8-Gaussians, even though the drift loss only matches marginals and does not enforce a flow
cocycle?

This is a one-seed, 5 000-step 2-D toy screen. It is not an image-scale claim.

## Protocol

| item | setting |
| --- | --- |
| target | `eight_gaussians`, native 2-D, 4 096 train / 4 096 eval, seed 0 |
| model | 128-wide, 3-hidden-layer SiLU MLP, `time_features=4`, x-prediction |
| loss | pure `IntermediateMultiDrift` (`MeanFlowTrainerConfig(pmf_weight=0)`, pair_mode `IntermediateMultiDrift`) |
| training | 5 000 steps, batch 256, Adam `1e-3`, EMA 0.999 |
| drift field | Laplacian kernel, temperatures `(0.1, 0.5)`; 2 groups of 128, 128 positives per group |
| drift sampler | legacy uniform/conditional: `min_time=0.1`, `(0,1)` mass 0.1, `r=0` mass 0.1; `min_gap=0.05` |
| sampling | the same EMA model composed on decreasing grids of `K = 1, 2, 4, 8, 16` steps |
| grid | `t_k = 1 - 0.9 k / K` for `k=0..K-1`, then final jump to `0`; all intermediate `t >= 0.156` |
| metrics | energy distance and sliced W2 with target-to-target floors; intermediate marginal probe for `K=8` |

The model is **the same EMA network** for all `K`; only the number of compositions changes. The
grid avoids `t < 0.1` except the final jump to `0`.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.multistep_8gaussians.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.multistep_8gaussians.analyse
```

Outputs are under `experiments/out/one_step/multistep_8gaussians/` (git-ignored):
`records.json`, `multistep_samples.npz`, `intermediate_marginals.json`, `run.log`,
`checkpoint_IntermediateMultiDrift/`, the PNG, CSV and caption.

## Results

One seed, 5 000 steps, 128×3 SiLU MLP, batch 256, Adam `1e-3`. The same EMA model was composed
on decreasing grids; floors are target-to-target.

| K steps | energy | energy floor | sliced W2 | W2 floor |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.01411 | 0.00120 | 0.15779 | 0.09619 |
| 2 | 0.01322 | 0.00120 | 0.15189 | 0.09619 |
| 4 | 0.01119 | 0.00120 | 0.14238 | 0.09619 |
| **8** | **0.00895** | 0.00120 | **0.13050** | 0.09619 |
| 16 | 0.00938 | 0.00120 | 0.13636 | 0.09619 |

Intermediate marginals for the `K=8` grid: generated state at each grid time versus a fresh noised
target sample `p_t`.

| t | energy | energy floor |
| ---: | ---: | ---: |
| 0.8875 | 0.00534 | 0.00034 |
| 0.7750 | 0.00479 | 0.00045 |
| 0.6625 | 0.00320 | 0.00058 |
| 0.5500 | 0.00227 | 0.00061 |
| 0.4375 | 0.00134 | 0.00056 |
| 0.3250 | 0.00104 | 0.00055 |
| 0.2125 | 0.00238 | 0.00060 |

## Reading

1. **Multi-step helps this model, up to a point.** Energy falls from `0.01411` at `K=1` to
   `0.00895` at `K=8`; sliced W2 falls from `0.15779` to `0.13050`. The eight-mode structure
   sharpens visibly from `K=1` to `K=8`.
2. **More is not monotonically better.** `K=16` is slightly worse than `K=8` on both energy and
   W2 (`0.00938` / `0.13636`). This is consistent with error accumulation and the final jump,
   not with a consistent flow.
3. **It still does not beat drifting alone.** The pure `DriftTrainer` baseline on this target
   had energy `0.00528`; `K=8` is `0.00895`. Its sliced W2 (`0.13050`) is lower than the Drift
   baseline's `0.14334`, so the two metrics disagree in ranking.
4. **Intermediate marginals are close but not exact.** The generated intermediate energies are
   `0.0010-0.0053` against floors of about `0.0003-0.0006`; the errors rise toward the final jump.
   The final endpoint energy `0.00895` is larger than every intermediate marginal error, so the
   last `0.2125 -> 0` jump contributes a substantial part of the endpoint error.
5. **The composition is distributionally useful but not a flow.** The same model improves when
   composed, yet nothing enforces \(F(r,s)\circ F(s,t)=F(r,t)\). The shallow optimum at `K=8` and
   the residual ring connections in the figure are consistent with that limitation.

## Caveats

- One seed, 5 000 steps, 2-D toy; no error bars.
- Grid intermediate times are kept at or above the training `min_time=0.1`; the final jump to 0
  is larger than the intermediate steps.
- The drift loss matches marginals only; there is no pMF identity or consistency loss.
- The `K=8` endpoint is better than this model's one-step sample but still above the Drift
  baseline on energy and far from the floor.
