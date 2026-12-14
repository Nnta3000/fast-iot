# mean_flow_swiss_roll — the paper-relevant 2-D manifold test

**Status: first projected Swiss-roll check (one seed, 5 000 steps).** This is a diagnostic for the
current MeanFlow implementation, not a full paper reproduction and not the drift/CFM comparison.

## Question

The native 2-D toys were not the paper's setting: pMF's claim is about a **low-dimensional data
manifold embedded in a high-dimensional observation space**. This study uses the paper's kind of
test: a standard 2-D Swiss roll projected into `D` dimensions by a fixed column-orthonormal matrix.
The question is whether **x-prediction** stays near the manifold and beats **u-prediction** as
`D` grows.

## Dataset

- Standard 2-D Swiss roll: `t = 1.5*pi*(1 + 2u)`, `(x, y) = t*(cos t, sin t)`.
- Scaled by 0.2 to keep coordinates in roughly `[-3, 3]`; this is an affine change of coordinates.
- Projected by a fixed seeded `D x 2` column-orthonormal matrix:
  - `D=2`: identity;
  - `D>2`: first two columns of a QR basis.
- The projection preserves pairwise distances, so the intrinsic geometry is unchanged.
- `n_train=4096`, `n_eval=4096`, seed 0, `D ∈ {2, 16, 512}`.

## Protocol

| item | setting |
| --- | --- |
| model | 7-layer, 256-wide ReLU MLP, `time_features=4`; x or u output |
| trainer | Adam, `lr=1e-4`, batch 256, 5 000 steps, one seed |
| sampler | `t=sigmoid(0.8+0.8N)`, `r=t` with probability 0.5, else `r=t*U`, `min_time=0.05` |
| sampling | one forward pass at `(r=0,t=1)`; t=1 is the noise side; network output x is the image |
| metrics | ambient energy distance and sliced W2, each with a target-to-target floor; residual to the target's 2-D PCA subspace; raw and EMA samples |

The exact paper sampler and initialization are not reproduced: this is a controlled first look at
x versus u, not a bit-identical paper run.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.analyse
```

Outputs are under `experiments/out/one_step/mean_flow_swiss_roll/` (git-ignored):
`records.json`, `snapshots_D*.npz`, `mean_flow_swiss_roll.png`, `mean_flow_swiss_roll.csv`,
`run.log`.

## Results

One seed, 5 000 steps, 7-layer 256-wide ReLU MLP, Adam `1e-4`.

| D | prediction | energy EMA | energy raw | energy floor | sliced W2 EMA | residual EMA | residual raw | windowed loss | final loss |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | x | 0.01489 | 0.04495 | 0.00112 | 0.1716 | 0 | 0 | 6.587 | 4.493 |
| 2 | u | 0.03648 | 0.06392 | 0.00112 | 0.2416 | 0 | 0 | 3.148 | 2.952 |
| 16 | x | 0.02642 | 0.09866 | 0.00112 | 0.0655 | 8.14e-4 | 2.52e-3 | 0.900 | 0.757 |
| 16 | u | 0.11757 | 0.12451 | 0.00112 | 0.1325 | 2.226e-1 | 2.440e-1 | 0.501 | 0.470 |
| 512 | x | 0.02432 | 0.02666 | 0.00112 | 0.0110 | 3.44e-3 | 4.27e-3 | 0.0153 | 0.0153 |
| 512 | u | 10.20691 | 10.18340 | 0.00112 | 0.8669 | 450.69 | 448.43 | 0.897 | 0.890 |

The residual is the mean squared distance to the target's 2-D PCA subspace. At `D=2` it is
identically zero because the ambient space is already two-dimensional; it is informative only for
`D=16` and `D=512`.

The sliced-W2 floor is 0.0436 at `D=2`, 0.01345 at `D=16`, and 0.00233 at `D=512`; the energy
floor is 0.00112 for all three because the projection is isometric.

## Reading

1. **The paper's x-versus-u trend is reproduced.** At `D=512`, x-prediction stays close to the
   Swiss-roll subspace (residual `3.4e-3`) while u-prediction collapses into a broad
   off-manifold cloud (residual `4.5e2`); ambient energy is `0.024` versus `10.2`. The visual
   shows the same contrast: x-prediction traces the roll, u-prediction fills the centre.
2. **The gap opens with dimension.** At `D=2` both methods fill the plane (residual is
   uninformative); at `D=16` x has residual `8.1e-4` versus u `0.223`; at `D=512` it is
   `3.4e-3` versus `4.5e2`. This is the manifold-hypothesis regime the paper describes, not the
   native 2-D toys.
3. **The x model is not fully converged.** Its `D=512` energy is `0.0243` against a `0.00112`
   floor; the one-step cloud is still broader than the target. The result is a clear
   x-versus-u separation, not a claim that the current recipe matches the paper's quality.
4. **EMA matters, but does not explain the failure.** Raw sampling is worse than EMA at
   `D=2` and `D=16` (e.g. x energy 0.099 raw vs 0.026 EMA at `D=16`); at `D=512` the u collapse
   is present in both. The mean-flow failure at high D is not an EMA-lag artifact.
5. **The loss is not a quality ranking.** At `D=16` u has a lower windowed loss (0.501 vs 0.900)
   but a much worse distribution; at `D=512` x has both the lower loss and the better
   distribution. Loss values must be read with the sample metrics.
6. **The native 2-D negative result is not the paper test.** The Swiss-roll check is the
   paper-relevant one, and it recovers the expected x-versus-u behavior. The native toys remain
   an under-budget observation, not evidence against pMF.


## Diagnostics

Two follow-ups on the same `D=512` x-prediction model:

### Euler with `r=t`

The learned instantaneous velocity `u(z,t,t)=(z-x(z,t,t))/t` was integrated from `t=1` to `t=0`:

| Euler steps | energy | sliced W2 | residual |
| ---: | ---: | ---: | ---: |
| 1 | 0.1707 | 0.0291 | 2.44e-3 |
| 2 | 0.0510 | 0.0159 | 2.45e-3 |
| 5 | **0.0243** | **0.0107** | **2.80e-3** |
| 10 | 0.0367 | 0.0128 | 4.26e-3 |
| 50 | 0.1850 | 0.0305 | 9.61e-3 |

The 5-step result is the best and is numerically close to the pMF one-step energy (`0.0243`), but the
1- and 50-step runs are much worse. The 50-step run crosses the training `min_time=0.05`; the 1-step
run is `x(z, r=t=1)`, not the pMF one-step sample at `(r=0,t=1)`. This diagnostic therefore does
not cleanly isolate the mean-flow term: the velocity model itself is not converged enough to
reproduce the roll robustly.

### Coverage near the inference corner

Measured on 200 000 sampler draws:

| quantity | current sampler | 10 % uniform mixture |
| --- | ---: | ---: |
| `P(t > 0.95)` | 0.36 % | 0.80 % |
| `P(t > 0.99)` | 5e-6 | 0.11 % |
| `P((t > 0.95) & (r < 0.05))` | 1e-4 | 2.2e-4 |
| `P(r = t)` | 49.9 % | ~50 % |

The one-step corner `(r=0, t=1)` has essentially no training mass. That is a plausible
contributor to the broad one-step cloud: the model is being asked to extrapolate to a corner it
almost never sees. The paper's exact sampler is not reproduced here; this coverage is a property
of the current implementation.

Artifacts: `experiments/out/one_step/mean_flow_swiss_roll/diagnose_D512.json` and
`diagnose_D512_samples.npz`.

## Caveats

- One seed and 5 000 steps; no error bars.
- The paper's exact `(t,r)` sampler, linear-layer initialization, token/bottleneck architecture,
  Muon optimizer, LPIPS/ConvNeXt and CFG are not reproduced.
- This is a diagnostic, not an ImageNet claim and not a comparison against drift or CFM.
- The native 2-D check remains an under-budget negative observation; this Swiss-roll test is the
  relevant one for the manifold hypothesis.
