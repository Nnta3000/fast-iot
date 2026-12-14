# mean_flow_swiss_roll_5k — 5k-step pMF toy check

## Question

Can `x`-prediction produce a usable one-step sample on a projected noisy Swiss roll with the
paper's stated toy backbone and a normal 5 000-step budget?

## Protocol

| item | setting |
| --- | --- |
| data | 2-D Swiss roll, Gaussian noise `0.15` added **before** projection, fixed `D×2` column-orthogonal projection |
| dimensions | `D = 2, 8, 16, 512` |
| train set | 20 000 points |
| model | 7 hidden-layer, 256-wide ReLU MLP; raw `(r, t, t-r)` features |
| trainer | Adam, batch 512, 5 000 steps, one seed |
| sampler (legacy) | `t = sigmoid(0.8 + 0.8 N)`, `r=t` with probability 0.5, else `r=tU`; `min_time=0.05` |
| sampling | one forward pass at `(r=0, t=1)` |
| metrics | energy distance and sliced W2 with target floors; residual to the target's 2-D PCA subspace; nearest-target distance in the known 2-D projection; raw and EMA samples |

The local `NoisySwissRoll` class adds the noise in 2-D before projection. `DatasetSpec.noise`
would add it after projection, which is not the intended high-dimensional toy.

> **Sampler note.** The recorded numbers use the legacy conditional-uniform sampler
> (`t~logit-normal(0.8,0.8)`, `r=t` with probability 0.5, else `r=tU`, `min_time=0.05`).
> The local config now writes those values explicitly. `TimeSamplerConfig` defaults to the
> paper-style sorted-independent logit-normal sampler; reruns with the default will differ.

## Run

```bash
# quick learning-rate check at D=512, x only
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll_5k.run \
    --dims 512 --predictions x --lr 1e-4 --tag lr1e-4
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll_5k.run \
    --dims 512 --predictions x --lr 3e-4 --tag lr3e-4

# full grid with the chosen lr
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll_5k.run \
    --dims 2 8 16 512 --predictions x u --lr 3e-4 --tag main
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll_5k.analyse \
    --tag main
```

## Results

Final grid: `D = 2, 8, 16, 512`, `x` and `u`, 5 000 steps, batch 512, Adam `3e-4`, raw
`(r,t,t-r)` features. One seed.

| D | prediction | energy | energy floor | residual | curve NN median | curve floor |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | x | 0.01010 | 0.00064 | 0 | 0.0299 | 0.0224 |
| 2 | u | 0.00783 | 0.00064 | 0 | 0.0316 | 0.0224 |
| 8 | x | 0.00945 | 0.00064 | 6.72e-5 | 0.0299 | 0.0224 |
| 8 | u | 0.00978 | 0.00064 | 4.05e-2 | 0.0406 | 0.0224 |
| 16 | x | 0.01472 | 0.00064 | 1.52e-4 | 0.0336 | 0.0224 |
| 16 | u | 0.01200 | 0.00064 | 1.325e-1 | 0.0634 | 0.0224 |
| 512 | x | 0.01637 | 0.00064 | 1.267e-3 | 0.0330 | 0.0224 |
| 512 | u | 9.97370 | 0.00064 | 4.354e2 | 0.1131 | 0.0224 |

The curve metric is the nearest-target distance in the known 2-D projection; its floor
(`0.0224`) is the target's own nearest-neighbour spacing, inflated by the `0.15` 2-D noise.
At `D=2` the residual is identically zero because the ambient space is already two-dimensional.


## Reading

- **The high-D x-versus-u trend is clear.** By `D=8`, `u` already has residual `4.05e-2` versus
  `6.72e-5` for `x`; at `D=512`, `u` collapses into a broad Gaussian-like cloud (residual `435`,
  energy `9.97`) while `x` stays in the spiral band (residual `1.27e-3`, energy `0.0164`).
- **`x` is directionally correct but not clean at 5k.** At `D=512` its energy is still `25x` the
  target floor, and the visual is a broad band that fills part of the spiral interior. The median
  curve distance is only `1.5x` the target-spacing floor, so the sample is mostly on-manifold; the
  remaining error is coverage/thickness, not off-manifold collapse.
- **At `D=2` there is no x advantage.** Both arms produce broad clouds; `u` even has the lower
  energy (`0.0078` vs `0.0101`). The useful difference is specifically the high-dimensional
  manifold regime.
- **Verdict for this 5k toy:** the paper's x-prediction idea is doing what it is supposed to do —
  it avoids the high-D `u` collapse — but the current 5k recipe does not yet produce a clean
  one-step spiral. `u` is not a usable alternative at high `D`.

