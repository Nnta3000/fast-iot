# mean_flow_toys — first MeanFlow check on the native 2-D toys

**Status: basic check, one seed, not a paper reproduction.** This is a small diagnostic for the
new `MeanFlowTrainer`, not the cross-method comparison study.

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
| time sampler | `t = sigmoid(0.8 + 0.8 N(0,1))`, `r=t` with probability 0.5, otherwise `r=t*U`, `min_time=0.05` |
| sampling | one forward pass at `(r=0, t=1)`; t=1 is the noise side, the network output x is the image |
| evaluation | 4 096 generated vs a fresh 4 096-point target; energy distance and sliced W2, each with a target-to-target floor |

This is **not** the paper's projected high-dimensional toy, and it is **not** an ImageNet run.
The paper's full-region sampler and architecture are approximated here; only the algorithm
skeleton (x-prediction, JVP, one-step sample) is the same.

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

The visual makes the failure mode clear:

- **two-moons:** the generated cloud covers both moons and the gap between them; it is a broad
  blob, not a thin two-moon shape.
- **eight-Gaussians:** the generated cloud fills the interior of the ring and leaves the eight
  target modes as local peaks; it has not collapsed to one mode, but it is far too diffuse.
- **checkerboard4:** the generated cloud is a broad central mass over the board; it does not
  concentrate on the eight black cells.

This is a **negative basic check**: the one-step sampler and the training loop run, but at this
budget the distribution is not competitive with the target. It is not evidence about the paper's
method at its intended scale, and it is not a comparison against drift or CFM.

## Caveats

- One seed, 5 000 steps, one architecture; no error bars.
- Native 2-D targets, not the paper's projected Swiss-roll toy.
- Full `(r,t)` training is unstable at this budget in the current implementation; only the
  `r=t` diagnostic trains smoothly. That is a property of this check, not the paper's claim.
- No pixel DiT, LPIPS/ConvNeXt, Muon, CFG or ImageNet.
