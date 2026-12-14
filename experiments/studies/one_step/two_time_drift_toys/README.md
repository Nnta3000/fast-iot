# two_time_drift_toys — gradual two-time drift on native 2-D toys

**Question.** Does adding the gradual \((r,t)\) kernel-drift term to pMF improve the one-step
distribution over pMF alone and over the \((0,1)\)-only control? The implementation keeps the pMF
batch unchanged and adds a separate grouped drift batch with one \((r,t)\) per group.

This is a small CPU study, not an image-scale drifting claim.

## Protocol

| item | setting |
| --- | --- |
| targets | `two_moons`, `checkerboard4`; native 2-D |
| arms | `pmf`; `corner` drift at \((0,1)\); `r0` drift at \(r=0\) for all \(t\); `all` drift over every \(r\le t\) |
| model | 128-wide, 3-hidden-layer SiLU MLP, `time_features=4`, x-prediction |
| pMF batch | 256 samples, 5 000 steps, Adam `1e-4`, one seed, `t~sigmoid(0.8+0.8N)`, `r=t` with probability 0.5, `min_time=0.05`, gradient clip 5 |
| drift batch | separate 256 samples; 2 groups of 128; 128 independent positives per group |
| drift field | Laplacian kernel, temperatures `(0.1, 0.5)` in per-group normalized units |
| drift scaling | features divided by the median pairwise distance of the group's positives; `min_gap=0.05`; `min_time=0.1` |
| drift weight | `lambda=10`; warmup 500 steps; `(0,1)` mass 0.1 and `r=0` mass 0.1 in the `all` sampler |
| metrics | ambient energy distance and sliced W2, each with a target-to-target floor; EMA and raw one-step samples; pMF/drift window losses |

The `corner` and `r0` arms are controls, not stages of the implementation. The full method is
`all`.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.two_time_drift_toys.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.two_time_drift_toys.analyse
```

Outputs are under `experiments/out/one_step/two_time_drift_toys/` (git-ignored):
`records.json`, `samples_{target}_{arm}.npz`, `run.log`, `two_time_drift_toys.png`,
`two_time_drift_toys.csv`, and the caption file.

<!-- RESULTS -->

## Reading

<!-- READING -->

## Caveats

- One seed and 5 000 steps; no error bars.
- Native 2-D toys only. The projected Swiss-roll high-dimensional test is separate.
- The drift field is identity-feature kernel drifting; no learned encoder.
- The drift loss uses a per-group positive scale; `lambda=10` is fixed across arms and was chosen
  from a short loss-scale smoke run, not tuned for a win.
- `corner` and `r0` are controls for the gradual hypothesis; they are not the proposed method.
