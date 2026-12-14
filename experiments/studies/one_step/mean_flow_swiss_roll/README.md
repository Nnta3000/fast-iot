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
| sampler (legacy) | `t=sigmoid(0.8+0.8N)`, `r=t` with probability 0.5, else `r=t*U`, `min_time=0.05` |
| sampling | one forward pass at `(r=0,t=1)`; t=1 is the noise side; network output x is the image |
| metrics | ambient energy distance and sliced W2, each with a target-to-target floor; residual to the target's 2-D PCA subspace; nearest-target curve distance in that plane; raw and EMA samples |

The exact paper sampler and initialization are not reproduced: this is a controlled first look at
x versus u, not a bit-identical paper run.

> **Sampler note.** The recorded numbers use the legacy conditional-uniform sampler
> (`t~logit-normal(0.8,0.8)`, `r=t` with probability 0.5, else `r=tU`, `min_time=0.05`).
> The local config now writes those values explicitly. `TimeSamplerConfig` defaults to the
> paper-style sorted-independent logit-normal sampler; reruns with the default will differ.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.analyse
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.diagnose
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.arms
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.analyse_arms
```

`diagnose` retrains the `D=512` x model and runs the Euler/coverage checks. `arms` retrains four
5 000/10 000-step diagnostic arms; `analyse_arms` only reads their saved JSON and the main
records.

Outputs are under `experiments/out/one_step/mean_flow_swiss_roll/` (git-ignored):
`records.json`, `snapshots_D*.npz`, `mean_flow_swiss_roll.png`, `mean_flow_swiss_roll.csv`,
`run.log`, `diagnose_D512.json`, `diagnose_D512_samples.npz`, `checkpoint_D512_x/`,
`diagnose_arms_D512.json`, `diagnose_arms_D512.csv`, `diagnose_arms_D512_regions.csv`,
`diagnose_scale_D.csv`.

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
   floor; the one-step cloud is still broader than the target. The nearest-target curve distance
   in the 2-D PCA plane is `0.29`, while the target's own spacing is `0.0014`; the residual
   `3.4e-3` only measures off-manifold error, not the blur along the manifold. The result is a
   clear x-versus-u separation, not a claim that the current recipe matches the paper's quality.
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

The follow-ups below use the same `D=512` x-prediction recipe unless noted.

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

Measured on 200 000 sampler draws. The 10 % mixture draws `t` uniformly on `[min_time, 1]` and
`r` uniformly on `[0, t]`; it approximates, but does not reproduce, the paper's longer-training
mixture.

| quantity | current sampler | 10 % broad mixture |
| --- | ---: | ---: |
| `P(t > 0.95)` | 0.36 % | 0.82 % |
| `P(t > 0.99)` | 5e-6 | 0.12 % |
| `P((t > 0.95) & (r < 0.05))` | 1e-4 | 3.15e-4 |
| `P(r = t)` | 49.9 % | 44.9 % |

The one-step corner `(r=0, t=1)` has essentially no training mass. That is a plausible
contributor to the broad one-step cloud: the model is being asked to extrapolate to a corner it
almost never sees. The paper's exact sampler is not reproduced here; this coverage is a property
of the current implementation.

Artifacts: `experiments/out/one_step/mean_flow_swiss_roll/diagnose_D512.json` and
`diagnose_D512_samples.npz`.

### Loss scale versus data signal

The target is a fixed-scale 2-D manifold: its mean ambient norm is `1.87` at every `D`, while its
per-coordinate standard deviation falls as `1/sqrt(D)`. The velocity target `v = epsilon - x` is
therefore dominated by the unit-variance noise; the data contributes only `std(x)^2` to each
coordinate's variance. The table compares the final x/u loss to that signal.

Config: 7-layer 256-wide ReLU MLP, 5 000 steps, Adam `1e-4`, one seed. `RMS velocity error =
sqrt(final_loss)`; `relative loss = final_loss / (1 + std(x)^2)`; `error / signal` is a rough
scale comparison because the loss averages over `(t,r)`.

| D | prediction | target std / coordinate | final loss | RMS velocity error | error / signal | relative loss |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | x | 1.3505 | 4.49271 | 2.1196 | 1.57 | 1.5910 |
| 2 | u | 1.3505 | 2.95157 | 1.7180 | 1.27 | 1.0453 |
| 16 | x | 0.4338 | 0.75665 | 0.8699 | 2.01 | 0.6368 |
| 16 | u | 0.4338 | 0.47034 | 0.6858 | 1.58 | 0.3958 |
| 512 | x | 0.0755 | 0.01533 | 0.1238 | 1.64 | 0.0152 |
| 512 | u | 0.0755 | 0.89036 | 0.9436 | 12.51 | 0.8853 |

The absolute x loss falls by a factor of `293` from `D=2` to `D=512`, but the error-to-signal ratio
stays in `1.6-2.0`. At `D=512`, the x model's RMS velocity error is `0.124` per coordinate while
the data signal is `0.0755`: a `1 %` relative velocity loss is still an error `1.6x` the data
standard deviation. The u model at `D=512` has an error-to-signal ratio of `12.5`, which is the
same failure in a more extreme form.

This is why the absolute loss is not comparable across dimensions. The low `D=512` loss reflects
the shrinking data signal, not a better one-step distribution. x-prediction confines the error
mostly to the 2-D manifold but does not make the within-manifold error small.

Nor is the loss monotone in sample quality: at `D=2`, u has a lower final loss (`2.95`) than x
(`4.49`) but a worse energy (`0.036` vs `0.015`). The loss is dominated by the noise component
that both models fit; it does not rank the data fit.

### Diagnostic arms

Four controlled runs on the same target and model; `corner10` puts `10 %` mass at the exact
inference corner `(r=0,t=1)`, `uniform10` puts `10 %` mass on a uniform-`t`,
conditional-uniform-`r` draw (an approximation of the paper's longer-training mixture), and
`higher_lr`/`longer` train 10 000 steps at `1e-3`/`1e-4` with gradient clipping. One seed.

| arm | steps | lr | uniform | corner | energy EMA | residual EMA | sliced W2 EMA | windowed loss | corner coverage | corner rel MSE | corner cos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| corner10 | 5 000 | 1e-4 | 0.00 | 0.10 | 0.06924 | 2.537e-3 | 0.01785 | 0.01653 | 9.93e-2 | 0.0120 | 0.9940 |
| uniform10 | 5 000 | 1e-4 | 0.10 | 0.00 | 0.01633 | 1.929e-3 | 0.00944 | 0.01500 | 3.05e-4 | 0.0181 | 0.9910 |
| higher_lr | 10 000 | 1e-3 | 0.00 | 0.00 | 3.47e8 | 6.18e16 | 1.35e7 | 2.81e30 | 1.0e-4 | 1.08e31 | 0.0006 |
| longer | 10 000 | 1e-4 | 0.00 | 0.00 | 0.01471 | 2.102e-3 | 0.00849 | 0.01922 | 1.0e-4 | 0.0143 | 0.9929 |

Reference: the original 5 000-step run has energy `0.02432`, residual `3.44e-3`, sliced W2
`0.0110` and windowed loss `0.0153`. Coverage values in the table are separate 200 000-draw
probes; the dedicated coverage section reports the `diagnose_D512.json` draw.

- **Exact corner mass is not a free fix.** Among the stable arms, `corner10` has the lowest corner
  relative MSE (`0.0120`) but the worst energy (`0.069` vs the `0.024` reference). A point mass at
  the corner trains the corner PDE but distorts the bulk of the one-step map.
- **Broad coverage helps more than the corner.** `uniform10` reaches energy `0.0163` and residual
  `1.93e-3` in 5 000 steps, nearly matching the 10 000-step `longer` arm at half the compute. Its
  corner coverage is only `3.05e-4`, so the gain comes from the rest of the `(r,t)` triangle, not
  from the exact corner.
- **More steps help slowly.** `longer` improves energy from `0.0243` to `0.0147` and residual from
  `3.44e-3` to `2.10e-3`, but the energy is still `13x` the `0.00112` floor and the sliced W2 is
  `3.6x` its `0.00233` floor.
- **Higher lr is not a shortcut.** `higher_lr` diverged even with gradient clipping; its metrics
  are finite but enormous. The JVP objective is numerically sensitive, so the stable `1e-4` is
  part of the recipe, not a conservative default.
- **The loss is not a quality ranking.** `longer` has a higher windowed loss (`0.0192`) than the
  5 000-step reference (`0.0153`) but a better sample. Read the sample metrics, not the scalar
  loss.

### Where the loss is paid

Relative mean-flow MSE by `(r,t)` region for the stable arms. `diag` is `r=t`; `corner` is the
exact `(0,1)` point; `offdiag_t1` is the near-noise off-diagonal band; `mid` is the bulk; `t0` is
`t in [0.05, 0.20]`.

| arm | diag | corner | offdiag_t1 | mid | t0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| corner10 | 0.0105 | 0.0120 | 0.0133 | 0.0162 | 0.0164 |
| uniform10 | 0.0101 | 0.0181 | 0.0116 | 0.0175 | 0.0064 |
| longer | 0.0103 | 0.0143 | 0.0120 | 0.0155 | 0.0171 |

All stable arms have `1-2 %` relative MSE in every region, and the cosine is `0.991-0.995`
throughout. The corner is not a loss outlier. The high cosine is misleading: both `V` and `v` are
dominated by the noise component, so a high cosine and a low relative MSE are compatible with a
large data-component error. `corner10` has the best corner MSE but the worst energy; `uniform10`
has a worse corner MSE but the better sample. The corner PDE is not the bottleneck by itself.

### Distance to the target curve

Nearest-target distance in the target's 2-D PCA plane; the target's own nearest-neighbour median
is `0.0014`.

| D | prediction | median EMA | mean EMA | median raw |
| ---: | --- | ---: | ---: | ---: |
| 2 | x | 0.3088 | 0.3292 | 0.3431 |
| 2 | u | 0.3743 | 0.3724 | 0.3870 |
| 16 | x | 0.3192 | 0.3389 | 0.3299 |
| 16 | u | 0.4341 | 0.4713 | 0.4296 |
| 512 | x | 0.2897 | 0.3178 | 0.2906 |
| 512 | u | 0.4347 | 0.4757 | 0.4234 |

x-prediction is closer to the curve than u-prediction at every dimension, and the gap grows with
`D` (`0.309` vs `0.374` at `D=2`; `0.290` vs `0.435` at `D=512`). But the x sample is still about
`200x` the target spacing thick, and its within-manifold sharpness is roughly constant across `D`.
Raw and EMA medians are nearly identical (`0.291` vs `0.290` at `D=512`), so EMA lag is not the
cause. The metric is one-sided (it does not penalize missing target regions), so read it together
with energy and sliced W2.

## Diagnosis

The measurements separate four issues, in order of importance for this recipe.

1. **The loss is dominated by the noise component.** The x velocity error is `1.6-2.0x` the
   target's per-coordinate signal at every `D`. At `D=512`, the x model's RMS error is `0.124`
   against a data std of `0.0755`; the one-step distribution is blurred along the manifold even
   though the off-manifold residual is small. x-prediction avoids the off-manifold part of this
   error because the network output is the data itself; it cannot avoid the on-manifold part. This
   is a property of the loss/parameterization in this high-D, small-data-scale setting, not a JVP
   bug.

2. **The one-step corner is under-sampled, but it is not the whole story.** The current sampler
   puts `P(t>0.95, r<0.05) = 1e-4`; the exact `(0,1)` point is never drawn. `corner10` shows the
   model can fit the corner PDE when forced, but the sample energy gets worse. `uniform10`, which
   spreads mass over the triangle, improves the sample at half the compute of the 10 000-step arm.
   The relevant object is the whole `(r,t)` distribution and its loss weighting, not a point mass
   at the corner.

3. **Optimization and budget are co-factors.** `longer` improves energy by `40 %` but remains
   `13x` the floor; `higher_lr` diverges even with clipping. The JVP objective is sensitive, and
   the 7x256 MLP/5 000-step recipe is under-budget relative to the paper's architecture and
   training length.

4. **The residual metric overstates success.** At `D=512`, the x residual `3.4e-3` looks excellent,
   but the curve distance is `0.29` and the energy is `0.024` against a `0.0011` floor. The
   residual only measures the 510 off-manifold directions; it is blind to the blur along the 2-D
   manifold. Report energy, sliced W2 and curve distance together.

What is **not** the issue:

- **The JVP math.** The Gaussian oracle test matches the analytic velocity to `1e-10`; the x-to-u
  conversion and the compound field are correct.
- **EMA lag.** Raw and EMA curve distances are nearly identical at `D=512` (`0.291` vs `0.290`),
  and the u collapse is present in both.
- **The x-versus-u trend.** It is the expected high-D behavior and is reproduced: x-prediction
  stays near the manifold, u-prediction does not.
- **A missing sampler option.** Uniform and corner mixtures are implemented and tested; the
  default sampler is unchanged.

Bottom line: with this recipe, pMF x-prediction learns the 2-D **subspace** at `D=512` but not the
distribution **along** it; u-prediction fails at both because it has to regress the large noise
vector. The corner coverage and the small model/budget make the on-manifold error worse, but they
are not the whole explanation. A drift/CFM comparison at this budget would mostly measure an
underfit pMF, so it should wait for a recipe that reduces the within-manifold error.

Hypotheses for the next recipe, not established here: a sampler with more boundary/off-diagonal
mass, a loss weight or endpoint term that emphasizes the data component, more capacity/steps with
a stable optimizer, and curve distance/sliced W2 as the primary metrics.

## Caveats

- One seed; the main grid is 5 000 steps, and the arms include two 10 000-step runs. No error bars.
- The `higher_lr` arm diverged; it is reported as a failed arm, not as evidence about pMF.
- The curve distance is a one-sided nearest-target diagnostic; the target-to-target median
  (`0.0014`) is a spacing, not a formal floor.
- At `D=2` the off-manifold residual is identically zero; the curve distance is the informative
  within-manifold metric there.
- The paper's exact `(t,r)` sampler, linear-layer initialization, token/bottleneck architecture,
  Muon optimizer, LPIPS/ConvNeXt and CFG are not reproduced.
- This is a diagnostic, not an ImageNet claim and not a comparison against drift or CFM.
- The native 2-D check remains an under-budget negative observation; this Swiss-roll test is the
  relevant one for the manifold hypothesis.
