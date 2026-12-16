# mnist_grid — pixel-space drift, pMF and intermediate drift on MNIST

**Question.** With identity-pixel features, one shared 784-pixel MLP family and one training
budget, how do the pure corner drift loss, pMF, the two-time intermediate drift losses and the
pMF+drift hybrids compare on MNIST under pixel-space metrics plus a small MNIST classifier?

This is a three-seed screen on a small MLP with identity pixels. It is not an image-scale
claim. Raw weights are the primary short-run report; EMA weights are also logged and plotted.
The pre-fix grid is archived under `experiments/out/one_step/mnist_grid_v1_damped/` and its
numbers are superseded.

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
| weights logged | every arm/seed saves both raw and EMA state dicts to `weights/weights_{arm}__seed{seed}__lr{lr}.pt` |
| weights | pure arms `pmf_weight=0`, drift weight 1; hybrids `pmf_weight=1`, drift weight 1; pMF alone `pmf_weight=1`, no drift |
| pMF sampler | `TimeSamplerConfig()` paper default: logit-normal `(-0.4, 1.0)`, sorted-independent pairing, off-diagonal probability 0.25, `min_time=1e-3`, `corner_prob=0` |
| drift sampler | `TimeSamplerConfig(off_diagonal_prob=1.0, corner_prob=0.1)`; `r_zero_prob=0.1`, `min_gap=0.05`, `warmup_steps=0` |
| drift batch | 256 (1 group × 256), 256 positives in that group; `Drift` baseline `n_pos=256` |
| drift loss | `loss_weighting="raw"`: per-group raw-pixel MSE averaged uniformly over valid groups (equal pair weight); at corner this equals `DriftTrainer` |
| drift kernel | Laplacian, temperatures relative `(0.035, 0.177)` of the median pairwise positive distance; both temperatures summed; `Drift` uses the fixed train median `20.248` (raw temperatures ≈`(0.709, 3.584)`), the two-time loss uses each group's positive median (~`20.4`) for kernel normalization |
| feature map | identity pixels for every drift field and for pMF; no pretrained encoder |
| metrics | identity-pixel RBF MMD (bandwidth fixed per seed from the real-vs-real floor), identity-pixel Gaussian FID, plus a small MNIST CNN classifier's 64-d penultimate-feature Fréchet distance, top-1 class coverage, coverage ≥ 5 %, and mean softmax confidence; 2 048 samples per arm/seed; raw and EMA samples at `(r=0, t=1)` |
| pixel floors | per seed: two disjoint 2 048-image train draws; mean MMD floor `0.00041`, mean pixel-FID floor `5.83` |
| classifier | two 3×3 conv layers (16/32 channels) → 64-d ReLU penultimate features → 10-way head; trained on MNIST train 60k for 10 epochs, Adam `1e-3`, batch 256, seed 0; **test accuracy 0.9879** |
| classifier feature floor | real-vs-real feature FID on the same two train draws: `3.39`, `6.57`, `4.42` for seeds 0/1/2 (mean `4.79`) |
| hardware | RTX 4060 Laptop 8 GB, CUDA; peak VRAM `0.04 GB` allocated / `0.07 GB` reserved per arm |

`Drift` is the canonical time-free `DriftTrainer`; `MeanFlowDrift` is the pure corner loss on
the same `MeanFlowMLP` used by every other arm. The three `pMF+*` arms keep both the pMF term
and the drift term active; `corner` in `pMF+Drift` is the ordinary drifting-paper loss at
`(0, 1)`. `MeanFlowDrift`, `IntermediateDrift` and `IntermediateMultiDrift` isolate the drift
pair mode on the same network/optimizer/budget/batch/kernel setup.

## Loss-scale correction and parity check

The first grid (archived) had a shared loss-scale bug in `two_time_drift_loss`:
features and the regression loss were both divided by the per-group median positive distance
`s ≈ 20.4`, so the two-time drift loss/gradient was ~`1/s² ≈ 1/410` of `DriftTrainer`'s raw-pixel
loss. With Adam `eps=1e-8`, `MeanFlowDrift`'s gradient RMS was ~`1e-8` (same order as `eps`),
damping its effective updates; `MeanFlowDrift` under-trained/partially collapsed while `Drift`
learned. The old grid also split the drift batch into two 128+128 groups, whereas `Drift` used
one 256+256 field.

**Cheap diagnostic (old code, seed 0, 5 000 steps, everything else unchanged):** setting only
Adam `eps=1e-12` for `MeanFlowDrift` changed EMA RBF MMD/pixel FID from `0.04599 / 173.55` to
`0.02327 / 95.30`, and raw to `0.01503 / 80.22` (old `Drift` seed 0: `0.03262 / 117.70`). The
gap closed immediately, confirming the loss-scale/Adam-`eps` diagnosis; the model class was not
the blocker.

**Fix implemented and used below:**

1. `two_time_drift_loss` now defaults to `loss_weighting="raw"`: the field is evaluated on the
   normalized features, the drift is multiplied back by `s`, and the per-group regression is
   computed in raw feature units and averaged uniformly over valid groups. This removes the
   accidental `1/s(r)²` pair weighting of the old normalized loss. `loss_weighting="normalized"`
   remains an explicit named option for reproducing the old weighting, and `feature_scale`
   optionally fixes `s`. The chosen default is equal weight per sampled `(r,t)` pair in raw
   pixel MSE, matching `DriftTrainer` at corner.
2. Every drift arm in this study now uses one 256-negative + 256-positive group, matching
   `Drift`'s batch, with the same relative Laplacian temperatures.
3. `tests/flow_matching_mean_flow_test.py` adds a parity test: with the same trainable map,
   batch, positives, field and feature scale, corner `two_time_drift_loss` matches
   `DriftTrainer`'s loss and parameter gradients.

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

Repeat the first command for seeds 1 and 2 (the driver merges records by arm, seed and learning
rate). Outputs under `experiments/out/one_step/mnist_grid/` (git-ignored): `records.json`, 24
`weights/weights_*.pt` (raw + EMA state dicts), 24 `samples_*.npz` (target/ema/raw), `run.log`,
`mnist_classifier.pt`, `classifier_rescore.json`/`.csv`,
`mnist_samples_grid.png`/`.csv`/`_caption.md`, `mnist_metrics.png`/`.csv`/`_caption.md`,
`mnist_classifier_metrics.png`/`.csv`/`_caption.md`.

## Pixel-space results

Three seeds (0, 1, 2), 5 000 steps, 128×3 SiLU MLP, batch 256, Adam `1e-3`, drift loss
`loss_weighting="raw"`, single 256+256 drift group; mean ± population std over seeds against the
MNIST eval split, 2 048 samples per seed. Raw weights are primary for short runs; EMA is logged
for comparison.

| arm | RBF MMD raw ↓ | pixel FID raw ↓ | RBF MMD EMA | pixel FID EMA |
| --- | ---: | ---: | ---: | ---: |
| Drift | 0.01850 ± 0.00145 | 88.42 ± 5.49 | 0.02886 ± 0.00278 | 108.56 ± 7.25 |
| pMF | 0.02603 ± 0.00272 | 83.61 ± 13.03 | 0.02648 ± 0.00293 | 79.53 ± 5.39 |
| MeanFlowDrift | 0.01960 ± 0.00111 | 86.56 ± 1.94 | 0.02608 ± 0.00066 | 102.20 ± 1.27 |
| IntermediateDrift | 0.04101 ± 0.00239 | 159.14 ± 8.13 | 0.04679 ± 0.00053 | 174.80 ± 4.34 |
| IntermediateMultiDrift | **0.01767 ± 0.00028** | 83.29 ± 2.44 | **0.01824 ± 0.00023** | 87.02 ± 1.01 |
| pMF+Drift | **0.00873 ± 0.00055** | **41.80 ± 0.29** | **0.00887 ± 0.00048** | **43.37 ± 0.72** |
| pMF+IntermediateDrift | 0.01927 ± 0.00088 | 57.98 ± 1.34 | 0.01920 ± 0.00143 | 59.41 ± 2.22 |
| pMF+IntermediateMultiDrift | 0.01886 ± 0.00128 | 56.52 ± 1.89 | 0.01879 ± 0.00137 | 57.98 ± 2.03 |

Pixel floors: mean MMD `0.00041`, mean pixel FID `5.83`. Sample grids are seed-0 raw samples in
`mnist_samples_grid.png`; metric bars with raw/EMA are in `mnist_metrics.png`.

### Pixel reading

1. **`MeanFlowDrift` and `Drift` now agree.** Raw MMD `0.01960` vs `0.01850`, raw pixel FID
   `86.56` vs `88.42` — the old `173.6` vs `117.7` gap is gone and the remaining difference is
   within seed spread. This confirms the loss-scale/batch fix.
2. **`IntermediateMultiDrift` is now the strongest pure arm on raw RBF MMD** (`0.01767`) and
   matches `pMF` on raw pixel FID (`83.29` vs `83.61`); `Drift`/`MeanFlowDrift` are close behind.
   `IntermediateDrift` (`r=0` for all `t`) remains much weaker (raw MMD `0.04101`, FID `159.14`).
3. **The hybrids are no longer pMF-dominated.** Fixing the 1/410 loss scale makes the drift term
   active: `pMF+Drift` is now clearly best on both pixel metrics (raw MMD `0.00873`, FID `41.80`),
   and the intermediate hybrids improve pMF's pixel FID to ~`57`. Drift weight remains fixed at 1
   (not tuned).
4. **Raw vs EMA:** raw is better for `Drift` and `MeanFlowDrift`, close for the rest; both are
   logged in `records.json` and `mnist_metrics.csv`.

## Classifier re-scoring

Both the `raw` and `ema` sample arrays for every arm/seed were scored with the small MNIST CNN
after the corrected grid run; no generative model was retrained for this re-score. Metrics:
64-d penultimate-feature Fréchet distance vs the seed's eval target, top-1 class coverage
(fraction of 10 classes predicted at least once), coverage ≥ 5 % (fraction of classes receiving
at least 5% of predictions), and mean max-softmax confidence.

### Raw weights (primary short-run report; 3 seeds, mean ± std)

| arm | feature Fréchet raw ↓ | class coverage | coverage ≥ 5 % | mean confidence |
| --- | ---: | ---: | ---: | ---: |
| Drift | 630.0 ± 39.2 | 1.00 ± 0.00 | 0.73 ± 0.09 | 0.7996 ± 0.0094 |
| pMF | 677.9 ± 36.0 | 1.00 ± 0.00 | 0.70 ± 0.08 | 0.6767 ± 0.0162 |
| MeanFlowDrift | 615.0 ± 32.2 | 1.00 ± 0.00 | 0.67 ± 0.05 | 0.8105 ± 0.0102 |
| IntermediateDrift | 1235.5 ± 70.1 | 0.63 ± 0.12 | 0.30 ± 0.08 | 0.6814 ± 0.0224 |
| IntermediateMultiDrift | **552.0 ± 31.7** | 1.00 ± 0.00 | 0.77 ± 0.05 | **0.8140 ± 0.0045** |
| pMF+Drift | **367.9 ± 12.4** | 1.00 ± 0.00 | 0.90 ± 0.00 | 0.7853 ± 0.0019 |
| pMF+IntermediateDrift | 600.0 ± 13.3 | 1.00 ± 0.00 | 0.80 ± 0.00 | 0.7257 ± 0.0087 |
| pMF+IntermediateMultiDrift | 590.2 ± 20.4 | 1.00 ± 0.00 | 0.80 ± 0.00 | 0.7251 ± 0.0087 |

Classifier feature floor: mean `4.79`; real target mean confidence `0.991`, coverage `1.00`.
EMA values are also logged; `EMA` hurts `Drift` (`630 → 840` feature Fréchet, confidence
`0.800 → 0.759`), `MeanFlowDrift` (`615 → 769`, `0.811 → 0.779`) and `IntermediateMultiDrift`
(`552 → 606`, `0.814 → 0.805`), while pMF/hybrids change little. Full raw/EMA values are in
`classifier_rescore.json`/`.csv` and `mnist_classifier_metrics.png`/`.csv`.

### Classifier reading

1. **`MeanFlowDrift` and `Drift` agree on the classifier too:** raw feature Fréchet `615.0` vs
   `630.0`, confidence `0.8105` vs `0.7996`, both coverage `1.00`. The fix closed the gap on
   both pixel and classifier metrics.
2. **`IntermediateDrift` still collapses** in coverage (`0.63` vs `1.00`) and feature Fréchet
   (`1235.5`), despite improving from the old `0.27` coverage after the loss-scale fix.
3. **Among good arms, `IntermediateMultiDrift` has the best raw feature Fréchet (`552.0`) and
   highest confidence (`0.8140`)**; `Drift`, `MeanFlowDrift` and `IntermediateMultiDrift` are
   much closer to each other than to the collapsed `IntermediateDrift`, while `pMF` has full
   coverage but lower confidence (`0.6767`) consistent with crisp-but-wrong samples. The best
   overall classifier score is `pMF+Drift` (`367.9`, coverage-5% `0.90`).
4. **Coverage alone is coarse:** good arms all have support coverage `1.00`, but class
   predictions remain skewed toward classes 0/1 for Drift/MeanFlowDrift/IntermediateMultiDrift
   (`coverage ≥ 5 %` `0.67–0.77`, normalized entropy ~`0.85–0.89` vs near-uniform real), whereas
   `pMF+Drift` is better balanced (`0.90`, entropy `0.956`). Predicted histograms are stored per
   row in `classifier_rescore.json`/`.csv`.

## Raw and EMA weights

The corrected run saves both raw and EMA model state dicts for every arm/seed in
`experiments/out/one_step/mnist_grid/weights/weights_{arm}__seed{seed}__lr{lr}.pt` (24 files,
keys `raw`, `ema`, `arm`, `seed`, `lr`, `trainer_config`), in addition to the raw/EMA sample
arrays and both raw/EMA metric rows. Raw weights are the primary short-run report; EMA is kept
for comparison.

## Caveats

- Three seeds, 5 000 steps, one small 128×3 MLP architecture, identity pixels only; no frozen
  CNN feature encoder (deferred by design).
- `IntermediateDrift` (clean-target `r=0` for all `t`) is still weak/collapsed under this setup;
  only `IntermediateMultiDrift` recovers good coverage/confidence.
- The two-time drift kernel normalizes features by each group's positive median (~`20.4`) while
  `Drift` uses the fixed train median (`20.248`); this ~1% estimator difference was left as is
  while the loss scale/weighting and 256+256 batch match were fixed. A parity test checks exact
  loss/gradient equality when the same feature scale is supplied.
- `loss_weighting="raw"` gives equal pair weight per valid group in raw pixel MSE; this is an
  explicit choice replacing the old implicit `1/s(r)^2` weighting. `loss_weighting="normalized"`
  is retained as a named reference option.
- The drift weight is fixed at 1 with no warmup/clipping and was not tuned after the loss-scale
  fix; hybrids changed substantially, so a weight sweep is a separate question.
- The re-scoring classifier is a small uncalibrated CNN (`98.79 %` test accuracy, 10 epochs,
  no augmentation); feature-Fréchet values are not comparable across classifiers and remain far
  above the real floor. No human sample-quality study was run.
- The old pre-fix grid is retained only under `experiments/out/one_step/mnist_grid_v1_damped/`
  and is superseded; do not mix its numbers into current tables.
