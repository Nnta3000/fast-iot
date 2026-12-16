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
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.rescore_classifier --device cuda
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.plot_classifier_rescore
```

Repeat the first command for seeds 1 and 2 with the same arguments (the driver merges records
by arm, seed and learning rate). Outputs are under
`experiments/out/one_step/mnist_grid/` (git-ignored): `records.json`, per-arm/per-seed
`samples_{arm}__seed{seed}__lr{lr}.npz`, `run.log`, `mnist_samples_grid.png`/`.csv`/
`_caption.md`, `mnist_metrics.png`/`.csv`/`_caption.md`, `mnist_classifier.pt`,
`classifier_rescore.json`/`.csv`, `mnist_classifier_metrics.png`/`.csv`/`_caption.md`, and
`weights/weights_{arm}__seed{seed}__lr{lr}.pt` (raw + EMA state dicts saved by runs after
this change).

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

## Classifier re-scoring

Because raw-pixel MMD/FID can reward blurry samples that are near the pixel mean and do not
measure whether a sharp sample is the right digit, the existing saved sample arrays were
re-scored with a small MNIST classifier. The generative models were **not retrained**; both
the `ema` and `raw` sample arrays in every `samples_*.npz` were scored for every arm/seed.

### Classifier and metric definitions

| item | setting |
| --- | --- |
| classifier | two 3×3 conv layers (16/32 channels, ReLU, max-pool) → 64-d ReLU penultimate layer → 10-way linear head; ~106k parameters |
| training | MNIST train (60 000), 10 epochs, Adam `1e-3`, batch 256, seed 0; deterministic cuDNN flags; no augmentation/dropout |
| held-out accuracy | **0.9879** on the MNIST test split (10 000 images) |
| checkpoint | `experiments/out/one_step/mnist_grid/mnist_classifier.pt` |
| feature Fréchet | Fréchet distance between Gaussians fitted to the 64-d penultimate ReLU features; 2 048 generated samples vs the seed's 2 048 eval target images |
| feature-FID floor | real-vs-real feature FID on the same disjoint 2 048-image train draws per seed (`3.39`, `6.57`, `4.42` for seeds 0/1/2; mean `4.79`) |
| class coverage | fraction of the 10 MNIST classes that appear at least once as the classifier top-1 prediction among 2 048 generated samples |
| coverage ≥ 5 % | fraction of classes receiving at least 5% of the top-1 predictions (less coarse than support coverage) |
| mean confidence | mean maximum softmax probability over the 2 048 generated samples |
| real references | target eval mean confidence `0.9909`, `0.9908`, `0.9888`; floor coverage `1.00` on all seeds |

Predicted class histograms and normalized predicted-class entropy are stored per row in
`classifier_rescore.json` and `classifier_rescore.csv`.

### Results (3 seeds, mean ± population std)

`raw` and `EMA` are the two sample arrays saved by the original run (`raw` model weights vs
EMA model weights). Every arm is scored for both.

| arm | weighting | feature Fréchet ↓ | class coverage | coverage ≥ 5 % | mean confidence |
| --- | --- | ---: | ---: | ---: | ---: |
| Drift | raw | 630.0 ± 39.2 | 1.00 ± 0.00 | 0.73 ± 0.09 | 0.7996 ± 0.0094 |
| Drift | EMA | 839.9 ± 63.4 | 1.00 ± 0.00 | 0.63 ± 0.09 | 0.7592 ± 0.0164 |
| pMF | raw | 677.9 ± 36.0 | 1.00 ± 0.00 | 0.70 ± 0.08 | 0.6767 ± 0.0162 |
| pMF | EMA | 711.6 ± 38.7 | 1.00 ± 0.00 | 0.67 ± 0.09 | 0.6739 ± 0.0164 |
| MeanFlowDrift | raw | 1256.8 ± 22.0 | 0.57 ± 0.05 | 0.20 ± 0.00 | 0.7167 ± 0.0093 |
| MeanFlowDrift | EMA | 1372.7 ± 12.5 | 0.50 ± 0.08 | 0.20 ± 0.00 | 0.6982 ± 0.0087 |
| IntermediateDrift | raw | 1579.0 ± 54.4 | 0.27 ± 0.05 | 0.17 ± 0.05 | 0.6685 ± 0.0735 |
| IntermediateDrift | EMA | 1618.9 ± 29.8 | 0.23 ± 0.05 | 0.17 ± 0.05 | 0.6241 ± 0.0435 |
| IntermediateMultiDrift | raw | 653.1 ± 19.4 | 1.00 ± 0.00 | 0.67 ± 0.09 | **0.8001 ± 0.0053** |
| IntermediateMultiDrift | EMA | 729.8 ± 6.2 | 1.00 ± 0.00 | 0.60 ± 0.08 | **0.7862 ± 0.0047** |
| pMF+Drift | raw | 661.3 ± 38.8 | 1.00 ± 0.00 | 0.77 ± 0.05 | 0.6839 ± 0.0198 |
| pMF+Drift | EMA | 696.3 ± 37.3 | 1.00 ± 0.00 | 0.70 ± 0.08 | 0.6826 ± 0.0197 |
| pMF+IntermediateDrift | raw | 674.1 ± 38.0 | 1.00 ± 0.00 | 0.70 ± 0.08 | 0.6778 ± 0.0170 |
| pMF+IntermediateDrift | EMA | 709.0 ± 39.5 | 1.00 ± 0.00 | 0.67 ± 0.09 | 0.6754 ± 0.0171 |
| pMF+IntermediateMultiDrift | raw | 673.8 ± 38.0 | 1.00 ± 0.00 | 0.70 ± 0.08 | 0.6780 ± 0.0170 |
| pMF+IntermediateMultiDrift | EMA | 708.8 ± 39.4 | 1.00 ± 0.00 | 0.67 ± 0.09 | 0.6756 ± 0.0171 |

Figure: `mnist_classifier_metrics.png` (three panels, raw vs EMA, seed mean ± std, floors and
real target confidence). CSV/caption accompany it.

### Classifier reading

1. **Mean confidence supports the visual read of the intermediate drift arm.**
   `IntermediateMultiDrift` has the highest mean confidence for both raw weights
   (`0.8001`) and EMA weights (`0.7862`), essentially tied with raw `Drift` (`0.7996`) and
   well above `pMF` (`0.6767` raw / `0.6739` EMA) and the hybrids (`~0.68`). The crisp pMF
   samples are classified with low confidence, consistent with being wrong/smeared digits.
2. **Class coverage separates the collapsed arms, not the good arms.** `Drift`, `pMF`,
   `IntermediateMultiDrift` and all hybrids cover all 10 classes (`coverage = 1.00`);
   `MeanFlowDrift` covers only `0.57` raw / `0.50` EMA and `IntermediateDrift` only
   `0.27` / `0.23`, matching their visual collapse. The 5%-share coverage is lower
   (`0.60`–`0.77` for good arms) because predictions are skewed toward a few classes
   (mostly 0/1 for `Drift` and `IntermediateMultiDrift`, class 8 elevated for pMF).
3. **Feature Fréchet separates collapse but gives a mixed ranking among the good arms.**
   Collapsed arms are far worse (`1257`–`1619`), while good arms cluster at `630`–`840`
   (floor `4.79`). On raw weights `Drift` (`630.0`) and `IntermediateMultiDrift`
   (`653.1`) beat `pMF` (`677.9`), but on EMA weights pMF (`711.6`) is slightly lower than
   `IntermediateMultiDrift` (`729.8`) and `Drift` (`839.9`). Values remain ~100× above the
   real-vs-real floor for every arm: all generators are still far from real MNIST in
   classifier-feature space.
4. **Raw vs EMA ordering differs by arm.** Raw weights are consistently better than EMA
   for `Drift` (confidence `0.800` vs `0.759`, feature FID `630` vs `840`), matching the
   raw-pixel MMD/FID result; `IntermediateMultiDrift` raw is also slightly better than its
   EMA (`0.800` vs `0.786`, `653` vs `730`). For `pMF` and hybrids, raw and EMA are nearly
   the same. The training driver now saves both raw and EMA state dicts per arm/seed for
   future runs; the original run did not persist them, so only its saved raw/EMA sample
   arrays can be re-scored here without retraining.
5. **Coverage alone is not enough.** A generator can cover all 10 classes while assigning
   most samples to a few classes with low confidence; report coverage together with
   confidence/entropy and feature Fréchet, and treat the classifier as a small uncalibrated
   network, not a substitute for a held-out human/classifier study.

## Caveats

- Three seeds and 5 000 steps; no error bars beyond seed mean±std, no significance tests.
- Identity pixels only; no frozen-CNN feature encoder (deferred by design). The collapse of
  `MeanFlowDrift` and `IntermediateDrift` is specific to this identity-pixel MLP setup and does
  not rule out those losses with an encoder or another architecture.
- One small MLP architecture (128×3 SiLU), batch 256, shared Adam `1e-3`; the LR and drift
  temperature were not re-tuned after the pilot/first collapse diagnosis.
- Drift weight is fixed at 1 with no warmup or gradient clipping; image-pixel loss scaling
  was not tuned, so the hybrid drift contribution is weak (see Reading 5).
- No human sample-quality study and no independently labelled class-conditional evaluation
  beyond the small trained classifier; the sample grid is seed 0 and qualitative.
- MMD bandwidth is fixed per seed from the real-vs-real floor sample; different seeds
  therefore use slightly different bandwidths (they share the same construction, not a single
  pooled constant). The metric figure plots per-seed values and mean bars.
- Model weight checkpoints from the original grid run were not saved, so the classifier
  re-score uses the saved raw and EMA sample arrays for every arm/seed (both are stored in
  `samples_*.npz`). `run.py` now saves raw and EMA state dicts per arm/seed for future runs,
  but producing those weights for this grid would require retraining.
- The re-scoring classifier is a small uncalibrated CNN (98.79% test accuracy) trained
  without augmentation; its penultimate features are 64-d ReLU activations. Feature-Fréchet
  numbers are not comparable across different classifiers and remain far above the
  real-vs-real floor for every generated arm.
