# mnist_grid — pixel-space drift, pMF and intermediate drift on MNIST

**Question.** With identity-pixel features, one shared 784-pixel MLP family and one training
budget, how do the pure corner drift loss, pMF, the two-time intermediate drift losses and the
pMF+drift hybrids compare on MNIST under pixel-space metrics only?

This is a three-seed screen on a small MLP with identity pixels. It is not an image-scale
claim and does not include a CNN feature-encoder ablation or classifier/class-coverage metrics.

## Protocol

| item | setting |
| --- | --- |
| target | `mnist`, 60 000 train / 10 000 eval, flattened 28×28 pixels in `[-1, 1]` |
| root | `/home/agent/Documents/mnist` (explicit; never downloaded by the library) |
| arms | `Drift`, `pMF`, `MeanFlowDrift`, `IntermediateDrift`, `IntermediateMultiDrift`, `pMF+Drift`, `pMF+IntermediateDrift`, `pMF+IntermediateMultiDrift` |
| model | 128-wide, 3-hidden-layer SiLU MLP, `time_features=4`; `GeneratorMLP` for `Drift`, x-prediction `MeanFlowMLP` otherwise |
| batch / steps | 256 / 5 000 |
| optimizer | Adam `1e-3`, EMA 0.999; no gradient clipping; no warmup |
| seeds | 0, 1, 2 |
| weights | pure arms `pmf_weight=0`, drift weight 1; hybrids `pmf_weight=1`, drift weight 1; pMF alone `pmf_weight=1`, no drift |
| pMF sampler | `TimeSamplerConfig()` paper default: logit-normal `(-0.4, 1.0)`, sorted-independent pairing, off-diagonal probability 0.25, `min_time=1e-3`, `corner_prob=0` |
| drift sampler | `TimeSamplerConfig(off_diagonal_prob=1.0, corner_prob=0.1)`; `r_zero_prob=0.1`, `min_gap=0.05`, `warmup_steps=0` |
| drift batch | 256 (2 groups × 128), 128 positives per group; `Drift` baseline `n_pos=256` |
| drift field | Laplacian kernel, relative temperatures `(0.035, 0.177)` of the median pairwise pixel distance; both temperatures summed |
| `Drift` field temperatures | relative temperatures × median pixel distance (20.248 from 512 train images; ~`(0.709, 3.584)` raw pixels) |
| two-time drift temperatures | relative temperatures `(0.035, 0.177)` in the per-group median-normalized feature space |
| feature map | identity pixels for every drift field and for pMF; no pretrained encoder |
| metrics | identity-pixel RBF MMD (primary; bandwidth fixed per seed from the real-vs-real floor sample) and identity-pixel Gaussian FID; 2 048 samples per arm/seed; EMA and raw one-step samples at `(r=0, t=1)` |
| floors | per seed: two disjoint 2 048-image train draws; mean MMD floor `0.00041`, mean pixel-FID floor `5.83` |
| hardware | RTX 4060 Laptop 8 GB, CUDA; peak VRAM `0.04 GB` allocated / `0.07 GB` reserved |

`Drift` is the canonical time-free `DriftTrainer`; `MeanFlowDrift` is the pure corner loss on
the same `MeanFlowMLP` used by every other arm. The three `pMF+*` arms keep both the pMF term
and the drift term active; `corner` in `pMF+Drift` is the ordinary drifting-paper loss at
`(0, 1)`, not a pure-drift run. `MeanFlowDrift`, `IntermediateDrift` and
`IntermediateMultiDrift` isolate the drift pair mode on the same network/optimizer/budget.

### Design notes

- The drift temperatures are set relative to the median pairwise pixel distance so the
  Laplacian kernel is at the same relative scale as in the 8-Gaussians grid (`0.1` and `0.5`
  at median distance `2.83`, i.e. roughly `0.035` and `0.177` after normalization). They were
  not tuned for image data.
- A 2 500-step LR pilot (`Drift` and `pMF`, Adam `1e-4`, `3e-4`, `1e-3`, seed 0) selected
  `1e-3` as the shared learning rate for the grid: pMF was poor/noisy at `1e-4` and improved
  with the larger steps, while Drift collapsed at all three tested learning rates. The grid
  uses one shared LR rather than per-arm tuning.
- An adaptive RBF bandwidth recomputed from generated+real samples distorted MMD for collapsed
  arms; the grid fixes the MMD bandwidth per seed from the real-vs-real floor sample and
  reuses it for every arm of that seed.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.run \
    --arms Drift pMF MeanFlowDrift IntermediateDrift IntermediateMultiDrift \
           pMF+Drift pMF+IntermediateDrift pMF+IntermediateMultiDrift \
    --steps 5000 --lr 1e-3 --seed 0 --device cuda --eval-samples 2048
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.analyse
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.plot_results
```

Repeat the first command for seeds 1 and 2 with the same arguments (the driver merges records
by arm, seed and learning rate). Outputs are under
`experiments/out/one_step/mnist_grid/` (git-ignored): `records.json`, per-arm/per-seed
`samples_{arm}__seed{seed}__lr{lr}.npz`, `run.log`, `mnist_samples_grid.png`/`.csv`/
`_caption.md`, `mnist_metrics.png`/`.csv`/`_caption.md`.

## Results

Three seeds (0, 1, 2), 5 000 steps, 128×3 SiLU MLP, batch 256, Adam `1e-3`; mean±population std
over seeds of the EMA and raw one-step sample metrics against the MNIST eval split.
Each seed uses 2 048 eval samples and 2 048-sample real-vs-real floors.

| arm | seeds | RBF MMD EMA ↓ | RBF MMD raw ↓ | pixel FID EMA ↓ | pixel FID raw ↓ | MMD floor | FID floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Drift | 3 | 0.02886±0.00278 | **0.01850±0.00145** | 108.56±7.25 | 88.42±5.49 | 0.00041 | 5.83 |
| pMF | 3 | 0.02648±0.00293 | 0.02603±0.00272 | 79.53±5.39 | 83.61±13.03 | 0.00041 | 5.83 |
| MeanFlowDrift | 3 | 0.04533±0.00071 | 0.04166±0.00054 | 172.11±1.03 | 163.37±2.40 | 0.00041 | 5.83 |
| IntermediateDrift | 3 | 0.05222±0.00120 | 0.05051±0.00238 | 200.93±5.91 | 197.61±8.23 | 0.00041 | 5.83 |
| IntermediateMultiDrift | 3 | **0.02319±0.00018** | 0.02093±0.00103 | 103.02±1.40 | 96.66±1.11 | 0.00041 | 5.83 |
| pMF+Drift | 3 | 0.02467±0.00261 | 0.02445±0.00248 | **67.94±3.44** | **70.60±6.76** | 0.00041 | 5.83 |
| pMF+IntermediateDrift | 3 | 0.02618±0.00291 | 0.02573±0.00273 | 76.21±4.20 | 79.62±10.36 | 0.00041 | 5.83 |
| pMF+IntermediateMultiDrift | 3 | 0.02618±0.00291 | 0.02573±0.00273 | 76.05±4.28 | 79.39±10.37 | 0.00041 | 5.83 |

Per-seed values and training times are in `records.json`; `analyse.py` reproduces this table.
Training on the RTX 4060 took 12.8 s (`Drift`), 26–29 s (pure two-time arms/pMF) and
49–52 s (hybrids) per arm; peak VRAM was 0.04 GB allocated / 0.07 GB reserved per arm.

Sample grids (seed 0, EMA, 10 images per arm) are in
`experiments/out/one_step/mnist_grid/mnist_samples_grid.png`; metric bars with seed scatter and
floors are in `mnist_metrics.png`. The CSV and caption accompany each figure.

## Reading

1. **Pure two-time drift depends sharply on the pair mode on identity pixels.**
   `IntermediateMultiDrift` trains consistently across all three seeds and has the best mean
   EMA RBF MMD (`0.02319±0.00018`, well below the collapsed arms and competitive with pMF); its
   grid shows diverse digit-like samples (mostly 9/7/5/0/1/6). `IntermediateDrift` (`r=0` for
   all `t`) collapses to a blurry blob across seeds (MMD `0.05222±0.00120`, FID
   `200.93±5.91`), and `MeanFlowDrift` (the `(0,1)` corner control on the same network)
   partially collapses to a few 8/9-like shapes (MMD `0.04533±0.00071`, FID `172.11±1.03`).
   The full two-time region, with noised positives at intermediate times, is the only pure
   two-time drift variant that avoids collapse here.
2. **Canonical `Drift` learns digits too, and its raw weights are stronger than its EMA.**
   `Drift` gives the best raw-sample MMD (`0.01850±0.00145`) and recognizable if blurry digit
   samples; its EMA MMD is `0.02886±0.00278` and EMA pixel FID `108.56±7.25`. EMA and raw
   rankings do not always agree, so both are reported.
3. **pMF and the hybrids form a separate metric regime from the pure drift arms.** pMF alone
   gets MMD `0.02648±0.00293` and pixel FID `79.53±5.39`; `pMF+Drift` has lower mean values on
   both metrics (MMD `0.02467±0.00261`, pixel FID `67.94±3.44`), though the MMD gap is within
   one seed standard deviation, while the two
   intermediate hybrids are nearly indistinguishable from each other and from pMF alone
   (MMD `0.02618`, FID ~76). The pMF and hybrid sample grids show noisy, ghosted strokes.
4. **The metrics disagree on the best arm.** `IntermediateMultiDrift` has the lowest mean RBF
   MMD, while `pMF+Drift` has the lowest mean pixel FID; `Drift`'s raw weights have the lowest
   MMD of any arm/weighting but a worse pixel FID. With three seeds this is a screen, not a
   significance claim; the seed spread for pMF/hybrid MMD is of the same order as the
   differences among them.
5. **Why the hybrids barely move away from pMF (hypothesis).** In the hybrid log the drift
   loss is ~`3e-6`–`2e-5` while the pMF loss is ~`0.48`–`0.64`, so with drift weight 1 the drift term
   contributes very little gradient on raw pixels compared with the pMF JVP term; the
   `pMF+Drift` corner term is slightly visible in pixel FID, whereas the intermediate terms
   are nearly inert at this weighting. A drift-weight or loss-scale calibration for image
   pixels was not run, so this is a hypothesis for the next grid.

## Caveats

- Three seeds and 5 000 steps; no error bars beyond seed mean±std, no significance tests.
- Identity pixels only; no frozen-CNN feature encoder (deferred by design). The collapse of
  `MeanFlowDrift` and `IntermediateDrift` is specific to this identity-pixel MLP setup and does
  not rule out those losses with an encoder or another architecture.
- One small MLP architecture (128×3 SiLU), batch 256, shared Adam `1e-3`; the LR and drift
  temperature were not re-tuned after the pilot/first collapse diagnosis.
- Drift weight is fixed at 1 with no warmup or gradient clipping; image-pixel loss scaling
  was not tuned, so the hybrid drift contribution is weak (see Reading 5).
- No classifier accuracy, class-coverage or sample-quality human study; metric 1
  (pixel-space MMD/FID) only. The sample grid is seed 0 and qualitative.
- MMD bandwidth is fixed per seed from the real-vs-real floor sample; different seeds
  therefore use slightly different bandwidths (they share the same construction, not a single
  pooled constant). The metric figure plots per-seed values and mean bars.
- Model checkpoints were not saved; the durable artefacts are the code and the recorded
  per-seed metrics/samples under the git-ignored output directory.
