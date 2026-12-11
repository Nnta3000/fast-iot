# drifting_two_gaussians — the first one-step toy

**Status: measured (2026-12).** This is the first study of a one-step generator in this
repository. It is a 2-D toy and says nothing about CIFAR/ImageNet or inverse OT.

## Question

Can a one-step generator be trained from **Gaussian noise** to a **two-Gaussian target** with the
kernel drifting loss, and what does the generated distribution look like while it trains? The
target is the paper's bimodal 2-D case; the source is N(0, I), so step 0 is exactly the Gaussian
the method starts from.

## Method

The trainer is `src/flow_matching/trainers/drift/DriftTrainer`:

1. draw `epsilon ~ N(0, I)`, generate `x = f(epsilon)` in one forward pass;
2. use the generated batch as the negative set and draw `n_pos` real positives;
3. compute the anti-symmetric kernel drifting field `V` (Algorithm 2, Laplacian kernel);
4. regress `phi(x)` to `sg(phi(x) + V(phi(x)))` with mean squared error.

There is no coupling, no time input and no ODE. The feature extractor is identity in this slice;
a pretrained multi-scale encoder is future work.

The generator is a residual MLP: `f(epsilon) = epsilon + MLP(epsilon)` with the MLP's output layer
zeroed at initialization. At step 0 the generated distribution is therefore exactly N(0, I), and
every inner weight except the output layer keeps its usual random initialization. Sampling uses
the evaluation EMA, not the raw model that produced the negatives.

## Protocol

| item | setting |
| --- | --- |
| target | `gaussian_mixture`, `modes=2`, `d=2`; centres (-2, 0) and (2, 0); base sigma 0.1 plus additive jitter 0.4 (effective sigma ≈0.41) |
| source | N(0, I) |
| training points | 8 192 |
| generator | residual MLP, width 128, 3 hidden layers, SiLU; zero output layer at init |
| loss | mean squared drift in identity feature space |
| positives / negatives | 256 real positives, 256 generated negatives per step |
| scale | 0.1 (Laplacian temperature; Gaussian sigma) |
| optimiser | Adam, learning rate 1e-3 |
| EMA | 0.999, used for sampling |
| budget | 10 000 steps per seed; seeds 0, 1, 2 |
| snapshots | steps 0, 100, 500, 1 000, 2 500, 10 000; the same 600 noise draws at every step |
| evaluation | 4 096 generated vs a fresh 4 096-point target sample |
| primary metric | energy distance, with a target-to-target floor |
| secondary metric | sliced 2-Wasserstein (512 projections), with its own floor |
| diagnostics | mode-weight error, mode-centre error, within-mode standard deviation |

The sliced W2 has a large finite-sample floor on this instance: two independent 4 096-point
target samples disagree by about 0.12 in sliced W2 because their mode counts differ by a few dozen
points. The record stores the floor and the energy distance; the energy distance is the number to
read.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.run \
  --steps 10000 --seeds 0 1 2 --tag v1
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.analyse \
  --tag v1
```

`run.py` writes `records.json`, `run.log` and one `snapshots_seed<k>.npz` per seed under
`experiments/out/one_step/drifting_two_gaussians/v1/` (git-ignored). `analyse.py` builds
`experiments/figures/out/F15_drift_two_gaussians.png` and the metadata pair in
`experiments/figures/metadata/`.

## Field variants and the first isolated comparison

`run.py --field` selects the drift field:

| `--field` | field |
| --- | --- |
| `laplacian` (default) | `LaplacianDriftField`, joint softmax, row/column normalization (Algorithm 2) |
| `gaussian` | `GaussianDriftField(noised=False)`: score at the clean `x`, separate softmaxes, same-batch negatives, diagonal removed |
| `gaussian_noised` | `GaussianDriftField(noised=True)`: the same field evaluated at `z = x + sigma * epsilon` |

The two Gaussian arms are deliberately identical in kernel, sigma, positive/negative
normalization, negative batch and scale. The only difference is `field_config.noised`, so a
difference in the result cannot come from a changed estimator. They return `sigma^2` times the
score difference (the mean-shift scale); neither is the exact KL velocity. The Laplacian field
remains the default and is unaffected.

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.run \
  --field gaussian --temperature 0.1 --steps 10000 --seeds 0 1 2 --tag gaussian
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.run \
  --field gaussian_noised --temperature 0.1 --steps 10000 --seeds 0 1 2 --tag gaussian_noised
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.field_compare \
  --tag-x gaussian --tag-z gaussian_noised --seed 0
```

`field_compare.py` writes `field_compare/gaussian_x_vs_noised.png` and a CSV table under the git-ignored
run directory, prints paired metrics, and probes both fields directly on the step-0 and final
generated batches with the same positives and negatives. It is a study-local diagnostic, not a
paper figure and not an F-number.

### First field-comparison result

Three seeds, 10 000 steps, `sigma=0.1`, the same target, identity features, separate softmaxes,
same-batch negatives and diagonal removal. The only config difference is `field_config.noised`.

| metric | `gaussian` | `gaussian_noised` | paired delta (`noised - clean`) |
| --- | ---: | ---: | ---: |
| energy distance | 0.01879 ± 0.02645 | 0.00898 ± 0.01340 | −0.00981 ± 0.03381 |
| energy floor | 0.00127 ± 0.00045 | 0.00127 ± 0.00045 | 0 |
| mode-weight error | 0.04207 ± 0.04602 | 0.02979 ± 0.02012 | −0.01229 ± 0.04928 |
| within-mode std | 0.41837 ± 0.00853 | 0.41334 ± 0.00110 | −0.00503 ± 0.00936 |
| final loss | 0.00818 ± 0.00229 | 0.00873 ± 0.00231 | +0.00056 ± 0.00123 |
| train seconds | 15.84 ± 0.39 | 16.50 ± 0.46 | +0.65 ± 0.15 |

Direct probe on the **same** `x`, positives and negatives, with only the evaluation point changed:

| snapshot | norm V(x) | norm V(z) | norm V(z)-V(x) | relative | cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| step 0 | 0.3871 | 0.3882 | 0.1416 | 36.6 % | 0.7629 |
| step 10 000 | 0.0371 | 0.0403 | 0.0357 | 96.1 % | 0.3552 |

The field probe shows the two definitions are genuinely different: at initialization the fields
differ by 36.6 % in norm with cosine 0.763. At 10 000 steps both fields are small, so the 96.1 %
relative difference is 0.036 in absolute norm, not a large field.

On this target the trained distributions are **not distinguishable beyond seed noise**: the
paired energy-distance delta is −0.0098 ± 0.0338, the sign changes across seeds (seed 0: `z`
worse; seeds 1 and 2: `z` better), and the mode-weight and width deltas have standard deviations
larger than their means. `gaussian_noised` has lower across-seed variance in this sample, but three seeds
cannot establish that. The visual is
`experiments/out/one_step/drifting_two_gaussians/field_compare/gaussian_x_vs_noised.png`; it shows both
arms reaching the two modes, with no visible separation between the rows.

This is a null result for the two-Gaussian target at `sigma=0.1`. The natural next test is a
non-Gaussian target (two-moons or checkerboard) and/or a larger `sigma`; tuning this run further
would not answer the field question.

## Results

Each row is one seed; the floor columns are independent target-to-target draws with the same
sample count. The energy distance is in data units (the metric is `2 E||X-Y|| - E||X-X'|| -
E||Y-Y'||`); the sliced W2 is also in data units.

| seed | energy distance | energy floor | sliced W2 | sliced W2 floor | mode weight error | within-mode std | final loss | train s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00038 | 0.00178 | 0.0489 | 0.1362 | 0.0017 | 0.4235 | 3.95e-4 | 17.3 |
| 1 | 0.00162 | 0.00091 | 0.1267 | 0.1039 | 0.0027 | 0.4256 | 3.45e-4 | 16.6 |
| 2 | 0.00091 | 0.00112 | 0.0817 | 0.1049 | 0.0012 | 0.4267 | 3.44e-4 | 16.7 |
| mean ± sd | 0.00097 ± 0.00062 | 0.00127 ± 0.00045 | 0.0858 ± 0.0391 | 0.1150 ± 0.0184 | 0.0019 ± 0.0008 | 0.4253 ± 0.0016 | 3.6e-4 ± 0.3e-4 | 16.9 ± 0.3 |

The initial energy distance, before any training step, is **0.4746 ± 0.0111** across the three
seeds. The target's effective within-mode sigma is **0.412**; the learned value is **0.4253 ±
0.0016** (about 3 % wider).

The figure `F15_drift_two_gaussians` uses seed 0. It shows the Gaussian source at step 0, the
first split into two lobes at step 100, the two separated modes from step 500, and the final
overlap with the target contours at 10 000. The loss printed in each panel is the instantaneous
training-batch mean squared drift at that step, not an average over the run.

## Reading

1. **The one-step generator reaches the target.** Energy distance falls from 0.475 before
   training to 0.00097 ± 0.00062, against a target-to-target floor of 0.00127 ± 0.00045. The
   model is at the floor within the resolution of 4 096 samples; the figure shows the two modes
   and the overlap.
2. **No mode collapse in these seeds.** The mode-weight error is 0.0019 ± 0.0008, i.e. about 0.2
   percentage points from 50/50; the mode-centre error is 0.0095 ± 0.0070. The generated modes
   are 3 % wider than the target, not narrower.
3. **The sampling cost is one forward pass.** Each reported sample is one MLP call; there is no
   ODE, no time input and no coupling. A 10 000-step seed takes about 17 s on CPU.
4. **Sliced W2 is not the metric to read here.** Its target-to-target floor is 0.1150 ± 0.0184,
   the same order as the model value 0.0858 ± 0.0391. A model can fall below a *different*
   target draw's floor because the floor is a finite-sample statistic, not a bound. The energy
   distance has a floor about two orders of magnitude smaller and resolves the change.
5. **The batch loss is noisy.** The panel labels fall from about 7e-4 at step 100 to about 4e-4
   and then fluctuate; the loss is computed on a fresh 256 + 256 batch each step, so it is not a
   smooth convergence curve. The distribution metrics, not the last batch loss, are the evidence.

## Caveats

- 2-D toy only; no CIFAR/ImageNet claim.
- Identity features only; the paper's multi-scale encoder is not implemented here.
- One kernel temperature; the `LaplacianDriftConfig` supports multiple temperatures through a
  `SumDriftField`, but this first toy does not sweep them.
- The energy-distance floor is not zero; differences below the floor are not resolved by 4 096
  samples.
- `source_init=random` exists as a diagnostic in `run.py`, but the reported runs use the Gaussian
  residual initialization.

## Files

| path | what it is |
| --- | --- |
| `run.py` | driver: target, generator, trainer, snapshots and records |
| `analyse.py` | F15 figure and metadata builder |
| `field_compare.py` | study-local `gaussian` vs `gaussian_noised` table, field probe and visual |
| `experiments/figures/out/F15_drift_two_gaussians.png` | the figure (git-ignored) |
| `experiments/figures/metadata/F15_drift_two_gaussians.{csv,caption.md}` | plotted points and caption |
| `src/flow_matching/trainers/drift/` | `DriftTrainer`, the kernel field and identity features |
