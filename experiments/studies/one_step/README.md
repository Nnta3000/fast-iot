# one_step — one-step generative methods

**Status: the first toy is measured (2026-12).** This is a study of **one-step generative
methods**, not inverse OT and not a coupling study. A one-step method trains a generator whose
sampling cost is a single forward pass: there is no ODE solver, no time variable and, for
drifting, no coupling.

The first instance is the paper's Gaussian-to-two-Gaussians toy from Deng et al.,
*Generative Modeling via Drifting* (2026), Algorithm 2. It is deliberately small: a 2-D target, a
small MLP and a few minutes of CPU time. It tests the training loop and the visualisation, not
CIFAR/ImageNet and not a pretrained feature encoder.

| study | question | report |
| --- | --- | --- |
| `drifting_two_gaussians/` | does a one-step drifting generator move Gaussian noise to a two-Gaussian target, and what does the evolution look like? | `drifting_two_gaussians/README.md` (canonical) |
| `eight_gaussians_grid/` | full 8-Gaussians grid: pure drift vs pMF vs pMF+drift hybrids with shared parameters | `eight_gaussians_grid/README.md` (pure drift beats hybrids; pMF poor at 1e-3) |
| `mean_flow_toys/` | does the current MeanFlowTrainer produce a usable one-step distribution on the native 2-D toys? | `mean_flow_toys/README.md` (under-budget observation) |
| `mean_flow_swiss_roll/` | does x-prediction stay on a projected Swiss-roll manifold and beat u-prediction as D grows? | `mean_flow_swiss_roll/README.md` (x-vs-u reproduced; x underfit) |
| `mean_flow_swiss_roll_5k/` | can x-prediction produce a usable one-step sample at 5k with the paper-style 7x256 MLP on a noisy projected Swiss roll? | `mean_flow_swiss_roll_5k/README.md` (x-vs-u clear; x underfit) |
| `two_time_drift_toys/` | does gradual (r,t) drift improve one-step pMF over corner-only and pMF alone? | `two_time_drift_toys/README.md` (corner wins; gradual no gain) |
| `pure_drift_8gaussians/` | do the pure IntermediateDrift/IntermediateMultiDrift losses train 8-Gaussians, compared with drifting alone? | `pure_drift_8gaussians/README.md` (Drift best; intermediate losses worse) |
| `multistep_8gaussians/` | does composing a pure IntermediateMultiDrift model on decreasing time grids improve 8-Gaussians? | `multistep_8gaussians/README.md` (K=8 best; improves K=1, below floor) |

The same study also holds the first isolated field comparison: `gaussian` versus `gaussian_noised` with
the same Gaussian kernel, sigma, normalization, negatives and scale. It is a diagnostic, not a
paper figure; see the study README.

## Why this is a separate axis

The `../flow_matching/` studies vary the **coupling** and measure NFE sweeps; their trainers are
pair-based and sample by integrating an ODE. A one-step method has neither a coupling nor an NFE
grid, so folding it into a coupling study would make the comparison meaningless. The shared code
is `src/flow_matching/`: `DriftTrainer` implements that method, the flow-matching trainers keep
their own contract.

The next one-step arms (a multi-scale encoder, a second target, a comparison against a 1-NFE flow
model) belong here. They should reuse `src/flow_matching/trainers/drift/`, not copy the field or
the trainer into a study.

## Run

From the repository root, with the package importable:

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.run \
  --steps 10000 --seeds 0 1 2 --tag v1
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.analyse \
  --tag v1
```

Outputs are under `experiments/out/one_step/drifting_two_gaussians/v1/` (git-ignored). The figure
is `experiments/figures/out/F15_drift_two_gaussians.png`; its metadata pair lives in
`experiments/figures/metadata/`.
