# Level 0 Section 4 — amended report

**Status: 2026-12-02.** The gate was not rerun. Section 4 was run on the six existing instances under the
2026-12-01 amendment. The run was stopped after **gaussians25 w64**; pinwheel5 was not trained. All tables below are
from saved `done.json` records.

> **Correction 2026-12-09 — invalid model-aligned rows.** The 2-D `mac_full`, `mac_topk` and learned-cost arms used
> `x0 - (v(x1,1)-x1)` for the `t=1` MAC error; the target requires `x0 + (v(x1,1)-x1)`. Their rows, and the
> stopping-rule, paired, occupancy and learned-diagnostics tables derived from them, are **invalid**. The
> `independent`/`w2`/`w2_pool` baselines and all CIFAR results are unaffected. The code is fixed in this commit; the
> 2-D model-aligned arms must be rerun before these numbers are cited.

## 1. Frozen verdict (pre-registered; first)

**Verdict: no model-aligned arm is credited at NFE 4.** The frozen rule is: beat the per-seed best of `w2` and
`w2_pool` by more than `max(2 SEM, 0.05 absolute for fractions)` in at least 4/5 seeds, with a learned cost also
beating its control. No arm passes on any instance.

| instance | primary metric | best base | best model arm | model value | gain | wins /5 | exact W2 base | exact W2 model |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| checkerboard4 w16 | in-support | 0.5704 | learned MLP 1e-2 | 0.5913 | +0.0209 | 0/5 | 0.2449 | 0.3244 |
| checkerboard4 w64 | in-support | 0.6195 | mac_full | 0.6573 | +0.0378 | 2/5 | 0.2218 | 0.4228 |
| gaussians25 w16 | coverage | 0.1600 | mac_topk λ=0.08 | 0.0960 | −0.0640 | 0/5 | 0.3515 | 0.5240 |
| gaussians25 w64 | coverage | 0.5120 | batchOT_mac_topk λ=0.02 | 0.3840 | −0.1280 | 0/5 | 0.3378 | 0.3409 |

The two positive in-support gains are below the 0.05 absolute threshold (and only 2/5 seeds on w64); their exact W2
is much worse than the baseline. On gaussians25 the model-aligned arms are substantially below the baseline on the
primary coverage metric. `learned_cost` never satisfies both the baseline threshold and the control check.
`mac_topk` on a random base is essentially `independent`; `mac_topk` on a W2 base is slightly worse than `w2`.

## 2. EXPLORATORY — paired differences

**Labelled EXPLORATORY:** this analysis was chosen after seeing the checkerboard results and does not change the
frozen rule. Full table: `LEVEL0_SECTION4_PAIRED.md` and `LEVEL0_SECTION4_PAIRED.csv`.

It gives, for every arm and instance, the paired per-seed difference against the best of `w2`/`w2_pool` for all four
metrics (in-support, coverage, exact W2, sliced W2) at NFE 2, 4, 8, with mean, sd and number of seeds improved.

**Threshold calibration.** On checkerboard4 w16, the gap between `independent` and the best baseline is 0.052
in-support (0.518 vs 0.570 at NFE4). The frozen absolute threshold is 0.05, i.e. **as large as that entire gap**. The
frozen rule cannot detect effects smaller than almost the whole independent-to-best-baseline difference; the paired
n+ counts are the exploratory complement. For example, the learned MLP 1e-2 has positive paired in-support gains on
some seeds but never clears the frozen 0.05 threshold, and its exact W2 is worse.

## 3. EXPLORATORY — learned-cost diagnostics

**Labelled EXPLORATORY.** Full table: `LEVEL0_SECTION4_LEARNED.md`.

- Both penalties were run: 1e-3 and 1e-2.
- Drift from identity: the 1e-3 linear/MLP arms drift far (mean 2.8–4.7; final 3.1–6.5), while the 1e-2 arms stay
  much closer (mean 0.54–1.38; final 0.60–2.11).
- Plan entropy (normalised by log(128²)) stays around 0.812–0.831 for every learned arm; no collapse to a
  permutation.
- Agreement with the exact-W2 plan is low at the identity start (0.092–0.106) and remains low at the end
  (0.023–0.120); the learned plans do not recover the W2 plan.
- **Middle-of-training values are N/A.** The running code saved only the final cost state, not a mid-training
  snapshot; the middle column was not fabricated. Start and end values are in the table.

## 4. EXPLORATORY — per-region occupancy

**Labelled EXPLORATORY.** Full table: `LEVEL0_SECTION4_OCCUPANCY.md`; every seed/region is in
`LEVEL0_SECTION4_OCCUPANCY.csv`.

Fractions are counts over all 4,096 generated samples. True proportions are 1/8 per black square, 1/25 per Gaussian
centre, 1/5 per pinwheel arm (pinwheel not run).

- **Checkerboard:** all arms **under-concentrate**, not over-concentrate. The best black-square fraction is
  0.083–0.100 versus the true 0.125; the minimum is 0.039–0.064. No model-aligned arm reaches the true per-cell
  proportion, and several are closer to uniform than `w2_pool`.
- **Gaussians25:** the maximum centre fraction is only 0.005–0.029 versus the true 0.040; the model-aligned arms do
  not over-concentrate mass in a few centres. `mac_full` and the MLP learned costs are the most diffuse, with
  minimum centre fractions near zero.
- The occupancy check therefore does not show a hidden mode-collapse advantage for the model-aligned arms; it shows
  under-coverage across the board.

## 5. Post-gaussians stopping rule

Full table: `LEVEL0_SECTION4_STOPPING_RULE.md`. For each model-aligned arm and width, count seeds where the arm
improves at least one of in-support/coverage **and** exact W2 over the per-seed best base at NFE4, both strictly >0.
Controls are excluded as diagnostics.

**Result: no arm reaches 3/5 on either width → STOP the toy study.** The strongest structural counts (mac_full 4/5 on
checkerboard w64, learned MLP 1e-2 5/5 on checkerboard w16) have **0/5** exact-W2 improvements; every `both` count is
0/5.

## 6. Time used and what is left

- **Completed:** 281 Section 4 runs: checkerboard4 w16/w64 (5 seeds each), gaussians25 w16/w64 (5 seeds each), all
  14 arms. Of these, 61 are re-evaluated gate baselines.
- **New-arm training:** 5.14 h measured on the 4060 (220 new runs), plus evaluation and report generation. Wall time
  spans the reboot; the run resumed from saved states without duplicating completed work.
- **Pinwheel5:** not trained. The watcher stopped the process at gaussians25 w64 70/70; one pinwheel baseline
  (`pinwheel5 w16 s0 independent`) completed in the few seconds before SIGTERM and is **excluded** from the report.
- **Remaining if continued:** pinwheel5 w16 and w64, 5 seeds × 14 arms × 2 widths = **140 runs**, estimated **~3 h**
  on the 4060, plus analysis. Level 1 and Level 2 remain unstarted.

## 7. Artifacts

- `LEVEL0_SECTION4_PER_SEED.csv` — every target/width/arm/seed/NFE metric row.
- `LEVEL0_SECTION4_PAIRED.md`, `LEVEL0_SECTION4_PAIRED.csv` — exploratory paired differences.
- `LEVEL0_SECTION4_LEARNED.md` — learned-cost drift/entropy/agreement.
- `LEVEL0_SECTION4_OCCUPANCY.md`, `LEVEL0_SECTION4_OCCUPANCY.csv` — per-region occupancy.
- `LEVEL0_SECTION4_STOPPING_RULE.md` — stopping-rule table.
- Visual grids: `experiments/out/flow_matching_headroom/level0_section4/figures/` — four 14-arm × NFE 1/2/4/8/32
  grids at seed 0 (`Level0Section4_*`), with captions and per-point CSVs under `figures/metadata/`. The earlier gate
  grids (`Level0Gate_*`, 4 arms × NFE 1/2/4/8) remain under
  `experiments/out/flow_matching_headroom/level0_gate/figures/`, including both pinwheel widths.
- Generated outputs: `experiments/out/flow_matching_headroom/level0_section4/`.
- Code: `level0_section4.py`, `level0_section4_report.py`, `level0_explore.py`, `level0_metrics.py`.
- No CIFAR, HELLO, inverse-OT, Level 1 or Level 2 claim is made.
