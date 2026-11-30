# Part A — cross-evaluated CFM loss (read-only)

Fixed held-out pairs: 10,000 CIFAR test images and one fixed noise set. Fixed t grid
`0.05, 0.25, 0.5, 0.75, 0.95`; batch 128. The saved 50k evaluation EMA checkpoints were loaded; **no training**.
The reflow teacher endpoints were generated 256 images at a time under `torch.no_grad` and moved to CPU. Pair properties
and records were written after each block. Peak memory: **0.819 GiB allocated / 0.889 GiB reserved**. No OOM.

Own-coupling loss is reported only for `independent`, `w2_mb`, `w2_sinkhorn` and `reflow_ref`. It is **not** reported
for `mac_full`, `mac_exact` or `teacher_routed_ot`: their coupling EMA / teacher bank is not saved, so the own rule
cannot be reproduced without substituting the evaluation EMA. No silent substitution was made.

## Mean CFM loss (over t and seeds; sd over those rows)

| model | independent pairs | exact W2 pairs | own pairs |
| --- | ---: | ---: | ---: |
| independent | **0.19755 ± 0.07861** | 0.17546 ± 0.08222 | 0.19755 ± 0.07861 |
| w2_mb | 0.20247 ± 0.07855 | **0.16977 ± 0.08359** | 0.16977 ± 0.08359 |
| w2_sinkhorn | 0.20227 ± 0.07862 | 0.16979 ± 0.08366 | 0.17030 ± 0.08356 |
| mac_full | 0.20115 ± 0.07858 | 0.17222 ± 0.08319 | not available |
| mac_exact | 0.20261 ± 0.07871 | 0.17188 ± 0.08314 | not available |
| teacher_routed_ot | 0.20274 ± 0.07855 | 0.17028 ± 0.08366 | not available |
| reflow_ref | 0.25656 ± 0.13806 | 0.21454 ± 0.14334 | **0.00214 ± 0.00208** (seed 0) |

The table mixes t values and seeds; the per-t and per-seed values are in `records.json` (210 records).

## Pair properties (10k held-out pairs)

| pair rule | mean squared displacement | distinct partners / batch | agreement with exact W2 |
| --- | ---: | ---: | ---: |
| independent | 3851.63 | 0.99466 | 0.000198 |
| exact W2 | 3732.96 | 1.00000 | 1.000 |
| Sinkhorn | 3735.53 | 0.77393 | 0.59088 |
| reflow own | 3048.13 | 1.00000 | n/a (synthetic endpoints) |

## What the numbers show

- The available own-coupling losses are **not** associated with worse FID in this set: `w2_mb` and `w2_sinkhorn`
  (own ≈0.170) have FID 69.78, `independent` (own 0.198) has FID 88.22, and `reflow_ref` (own 0.002, seed 0) has
  FID 60.29 at NFE4.
- The three arms whose FID is worse than `w2_mb` — `mac_full` 75.85, `mac_exact` 74.62, `teacher_routed_ot` 71.85 —
  do **not** have a lower cross-evaluated W2 loss: their W2 losses are 0.17222, 0.17188 and 0.17028, vs `w2_mb`
  0.16977.
- Therefore the data do **not** support the statement "lower own-coupling loss goes with worse FID." The decisive
  MAC/teacher own-coupling loss was not measured because the coupling weights/bank are not saved. This is a missing
  measurement, not a negative result for that specific hypothesis.
- The Sinkhorn plan is much softer than exact W2: 0.774 distinct partners vs 1.0 and 0.591 partner agreement; its
  total training loss is essentially the same as exact W2.

## A3 — training-loss curves

No training-loss curve is stored in the CIFAR `run.log` (step timestamps only) or the records. The Part A run has no
training. No loss curve can be reported.

## Files

- `experiments/out/flow_matching_headroom/part_a/records.json`
- `experiments/out/flow_matching_headroom/part_a/pair_properties.json`
- `experiments/out/flow_matching_headroom/part_a/part_a_meta.json`
- `experiments/out/flow_matching_headroom/part_a/run.log`
- Driver: `experiments/studies/flow_matching_headroom/part_a.py`

Part B was not launched. The six design questions and the server estimates are in the preceding message; no Part B
record exists.
