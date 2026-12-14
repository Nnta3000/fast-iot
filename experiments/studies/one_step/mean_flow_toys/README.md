# mean_flow_toys — first MeanFlow check on the native 2-D toys

**Status: under-budget negative observation, one seed, not a paper reproduction.** This is a
small diagnostic for the new `MeanFlowTrainer`, not the cross-method comparison study.

## Question

Does the current MeanFlow implementation produce a usable one-step distribution on the
repository's native 2-D toys? The paper's own 2-D toy is a Swiss roll projected into
`D = 2, 8, 16, 512`; that is **not** what this run uses. The point here is to inspect the actual
generated distribution on the targets the repository already has.

## Protocol

| item | setting |
| --- | --- |
| targets | `two_moons`, `eight_gaussians`, `checkerboard4` |
| data | 4 096 train / 4 096 evaluation points, `d=2`, seed 0 |
| model | `MeanFlowMLP`, width 128, 3 hidden layers, `time_features=4`, x-prediction |
| trainer | Adam, `lr=1e-4`, batch 256, 5 000 steps, one seed |
| time sampler (legacy) | `t = sigmoid(0.8 + 0.8 N(0,1))`, `r=t` with probability 0.5, otherwise `r=t*U`, `min_time=0.05` |
| sampling | one forward pass at `(r=0, t=1)`; t=1 is the noise side, the network output x is the image |
| evaluation | 4 096 generated vs a fresh 4 096-point target; energy distance and sliced W2, each with a target-to-target floor |

This is **not** the paper's projected high-dimensional toy, and it is **not** an ImageNet run.
The paper's full-region sampler and architecture are approximated here; only the algorithm
skeleton (x-prediction, JVP, one-step sample) is the same.

> **Sampler note.** The recorded numbers use the legacy conditional-uniform sampler
> (`t~logit-normal(0.8,0.8)`, `r=t` with probability 0.5, else `r=tU`, `min_time=0.05`).
> The local config now writes those values explicitly. `TimeSamplerConfig` defaults to the
> paper-style sorted-independent logit-normal sampler; reruns with the default will differ.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_toys.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_toys.analyse
```

The figure is a study-local diagnostic:

`experiments/out/one_step/mean_flow_toys/mean_flow_final.png`

It shows target (grey) and generated (orange) at steps 1 000 and 5 000 for each target. The CSV is
`experiments/out/one_step/mean_flow_toys/mean_flow_final.csv`; snapshots and records are in the
same directory (git-ignored).

## Results

| target | energy | energy floor | sliced W2 | W2 floor | final loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| two-moons | 0.05015 | 0.00058 | 0.19805 | 0.02389 | 2.4758 |
| eight-Gaussians | 0.08602 | 0.00120 | 0.51161 | 0.09619 | 8.9796 |
| checkerboard4 | 0.01779 | 0.00173 | 0.23034 | 0.04785 | 7.1286 |

Observed distribution:

- **two-moons:** the generated cloud covers both moons and the gap between them; it is a broad
  blob, not a thin two-moon shape.
- **eight-Gaussians:** the generated cloud fills the interior of the ring and leaves the eight
  target modes as local peaks; it has not collapsed to one mode, but it is diffuse.
- **checkerboard4:** the generated cloud is a broad central mass over the board; it does not
  concentrate on the eight black cells.

At this budget the one-step sampler and the training loop run, but the distribution is not close
to the target. This is an under-budget observation, not evidence about the paper's method at its
intended scale, and not a comparison against drift or CFM.

## What this does not establish

- **`r=t` loss decreasing is expected.** Training only on `r=t` is essentially Flow Matching, so a
  falling loss is not evidence about the full-region objective; its one-step sample at `(0,1)` is
  an untrained corner.
- **Single-batch losses are noisy.** The logged values are instantaneous batch losses every 500
  steps, not a windowed average, and the v-space loss has a nonzero floor. They should not be read
  as a convergence curve without a moving average.
- **The budget is small.** 5 000 Adam steps at `1e-4` are not the paper's recipe (`1e-3`,
  Muon; 160–360 epochs for images). The native result should be re-run with a longer budget and
  clipping before drawing conclusions.
- **Small-`t` blow-up is unlikely.** With `logit-normal(0.8,0.8)`, `P(t<0.1)` is about `1e-4`.
  The inference corner `(0,1)` has low training mass, which is the more relevant coverage issue.
- **The JVP check only verifies PyTorch's JVP.** It does not test the whole x→u→V pipeline; the
  Gaussian oracle test is still needed.
- **The native toys are not the paper's test.** The paper's claim concerns a low-dimensional
  manifold embedded in high dimensions; the projected Swiss-roll study is the relevant one.

## Next

`experiments/studies/one_step/mean_flow_swiss_roll/` is the first paper-relevant test: a 2-D
Swiss roll projected to `D=2/16/512`, x vs u, with ambient metrics plus the residual to the
target's 2-D PCA subspace. It reproduces the expected trend: at `D=512`, x-prediction has
residual `3.4e-3` and energy `0.024`, while u-prediction has residual `4.5e2` and energy `10.2`.
The x model is still underfit within the manifold: its nearest-target curve distance in the 2-D
PCA plane is `0.29` and its energy is about `13x` the target floor. The residual alone overstates
the success.

## Caveats

- One seed, 5 000 steps, one architecture; no error bars.
- Native 2-D targets, not the paper's projected Swiss-roll toy.
- Full `(r,t)` training is unstable at this budget and learning rate; that is an observation about
  this configuration, not a statement about the method.
- No pixel DiT, LPIPS/ConvNeXt, Muon, CFG or ImageNet.
