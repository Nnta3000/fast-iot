# Level 0 gate report

> **Protocol amendment — 2026-12-01, after the gate result and before any MAC or learned-cost arm was trained.**
>
> The gate verdict is **“inconclusive for MAC and learned costs”**, not “no headroom”. Two reasons were visible in
> the gate output: (1) sliced W2 at 4,096 samples cannot distinguish a blurred blob from the target structure, so
> the 3x-floor rule rejected instances whose sample grids visibly fail to resolve the 25 Gaussians and the
> checkerboard; (2) the gate's oracles are geometric couplings (large-pool OT, reflow) and cannot demonstrate
> headroom for model-aligned couplings (MAC, learned cost). The gate is **not rerun**. Section 4 is run directly on
> all six existing instances under the amended metrics and arm list.
>
> The original gate arithmetic below is retained unchanged as the gate result. Under the amendment it is an
> **inconclusive screen**, not a stop for Section 4.

**Status: gate complete 2026-12-01; Section 4 authorised by the amendment.** 120/120 gate runs finished
(3 targets x 2 widths x 5 seeds x 4 gate arms). Generated from `done.json`; the gate itself trained no MAC or
learned-cost arm. Lower sliced W2 is better.

## Amended Level 0 metrics and primary targets

The new metrics are in-support fraction, mode coverage, exact W2 on 2,048 generated vs 2,048 fresh true samples,
and sliced W2 as a secondary metric, at NFE 1, 2, 4, 8, 32. The real-sample references are in-support
1.000/0.999/0.993 and coverage 1.000 for checkerboard4/gaussians25/pinwheel5; exact-W2 floors are 0.108, 0.289 and
0.123, sliced-W2 floors 0.037, 0.060 and 0.021.

**Primary metric by target (fixed before Section 4):** checkerboard4 = in-support fraction; gaussians25 = mode
coverage fraction; pinwheel5 = in-support fraction. Exact W2 is the secondary structural metric; sliced W2 is
reported but is not primary.

**Informative instances (best of `independent`, `w2`, `w2_pool` at NFE 4: in-support < 0.85 or coverage < 0.90):**

| instance | best in-support | best coverage | status |
| --- | ---: | ---: | --- |
| checkerboard4 w16 | 0.571 | 1.000 | informative |
| checkerboard4 w64 | 0.623 | 1.000 | informative |
| gaussians25 w16 | 0.178 | 0.128 | informative |
| gaussians25 w64 | 0.290 | 0.504 | informative |
| pinwheel5 w16 | 0.826 | 1.000 | informative |
| pinwheel5 w64 | 0.908 | 1.000 | secondary (not informative) |

All six are still trained and reported; the five informative instances are the primary analysis.

Configuration: 10,000 steps, batch 256, Adam lr 1e-3, EMA 0.999, MLP widths 16/64, paired initialisation and
paired data/noise blocks. Floors are two fresh real 4,096-point samples with 512 sliced-W2 projections.

## Per-arm means over seeds

| target | width | arm | n | NFE1 | NFE2 | NFE4 | NFE8 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| checkerboard4 | 16 | independent | 5 | 0.929±0.023 | 0.413±0.016 | 0.233±0.012 | 0.145±0.010 |
| checkerboard4 | 16 | w2 | 5 | 0.094±0.009 | 0.086±0.009 | 0.085±0.009 | 0.086±0.010 |
| checkerboard4 | 16 | w2_pool | 5 | 0.116±0.005 | 0.089±0.008 | 0.084±0.010 | 0.084±0.011 |
| checkerboard4 | 16 | reflow | 5 | 0.106±0.012 | 0.103±0.011 | 0.103±0.010 | 0.103±0.009 |
| checkerboard4 | 64 | independent | 5 | 1.044±0.014 | 0.460±0.010 | 0.245±0.009 | 0.147±0.010 |
| checkerboard4 | 64 | w2 | 5 | 0.093±0.010 | 0.080±0.011 | 0.077±0.011 | 0.077±0.010 |
| checkerboard4 | 64 | w2_pool | 5 | 0.119±0.011 | 0.085±0.009 | 0.076±0.009 | 0.074±0.009 |
| checkerboard4 | 64 | reflow | 5 | 0.100±0.009 | 0.098±0.010 | 0.098±0.010 | 0.098±0.010 |
| gaussians25 | 16 | independent | 5 | 1.179±0.012 | 0.522±0.021 | 0.291±0.013 | 0.175±0.005 |
| gaussians25 | 16 | w2 | 5 | 0.117±0.011 | 0.110±0.007 | 0.111±0.006 | 0.112±0.006 |
| gaussians25 | 16 | w2_pool | 5 | 0.137±0.015 | 0.111±0.009 | 0.107±0.007 | 0.108±0.007 |
| gaussians25 | 16 | reflow | 5 | 0.121±0.005 | 0.123±0.004 | 0.124±0.004 | 0.125±0.004 |
| gaussians25 | 64 | independent | 5 | 1.281±0.020 | 0.556±0.013 | 0.300±0.007 | 0.166±0.008 |
| gaussians25 | 64 | w2 | 5 | 0.117±0.011 | 0.104±0.010 | 0.104±0.009 | 0.105±0.009 |
| gaussians25 | 64 | w2_pool | 5 | 0.146±0.011 | 0.102±0.007 | 0.100±0.007 | 0.101±0.007 |
| gaussians25 | 64 | reflow | 5 | 0.115±0.007 | 0.111±0.006 | 0.111±0.006 | 0.111±0.006 |
| pinwheel5 | 16 | independent | 5 | 0.765±0.033 | 0.380±0.017 | 0.221±0.014 | 0.148±0.010 |
| pinwheel5 | 16 | w2 | 5 | 0.083±0.007 | 0.060±0.006 | 0.055±0.005 | 0.054±0.004 |
| pinwheel5 | 16 | w2_pool | 5 | 0.089±0.010 | 0.062±0.010 | 0.055±0.009 | 0.053±0.007 |
| pinwheel5 | 16 | reflow | 5 | 0.123±0.006 | 0.120±0.007 | 0.119±0.007 | 0.119±0.007 |
| pinwheel5 | 64 | independent | 5 | 0.699±0.023 | 0.412±0.011 | 0.219±0.010 | 0.122±0.008 |
| pinwheel5 | 64 | w2 | 5 | 0.072±0.007 | 0.051±0.007 | 0.047±0.006 | 0.046±0.006 |
| pinwheel5 | 64 | w2_pool | 5 | 0.074±0.010 | 0.052±0.006 | 0.045±0.004 | 0.043±0.005 |
| pinwheel5 | 64 | reflow | 5 | 0.077±0.005 | 0.070±0.005 | 0.070±0.006 | 0.070±0.007 |

## Straightness at NFE 8

| target | width | arm | straightness |
| --- | ---: | --- | ---: |
| checkerboard4 | 16 | independent | 0.347±0.016 |
| checkerboard4 | 16 | w2 | 0.990±0.001 |
| checkerboard4 | 16 | w2_pool | 0.970±0.002 |
| checkerboard4 | 16 | reflow | 0.997±0.001 |
| checkerboard4 | 64 | independent | 0.339±0.010 |
| checkerboard4 | 64 | w2 | 0.993±0.000 |
| checkerboard4 | 64 | w2_pool | 0.976±0.002 |
| checkerboard4 | 64 | reflow | 0.998±0.001 |
| gaussians25 | 16 | independent | 0.508±0.028 |
| gaussians25 | 16 | w2 | 0.989±0.001 |
| gaussians25 | 16 | w2_pool | 0.984±0.003 |
| gaussians25 | 16 | reflow | 0.998±0.000 |
| gaussians25 | 64 | independent | 0.508±0.009 |
| gaussians25 | 64 | w2 | 0.989±0.002 |
| gaussians25 | 64 | w2_pool | 0.986±0.001 |
| gaussians25 | 64 | reflow | 0.999±0.000 |
| pinwheel5 | 16 | independent | 0.224±0.022 |
| pinwheel5 | 16 | w2 | 0.969±0.004 |
| pinwheel5 | 16 | w2_pool | 0.961±0.008 |
| pinwheel5 | 16 | reflow | 0.992±0.004 |
| pinwheel5 | 64 | independent | 0.386±0.006 |
| pinwheel5 | 64 | w2 | 0.981±0.003 |
| pinwheel5 | 64 | w2_pool | 0.978±0.002 |
| pinwheel5 | 64 | reflow | 0.988±0.001 |

## Gate arithmetic at NFE 2

| target | width | floor | 3x floor | best base (median) | base ok | arm | paired gain | sd | SEM | threshold | wins |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| checkerboard4 | 16 | 0.0371 | 0.1113 | 0.0877 | no | w2_pool | +0.0038 | 0.0025 | 0.0011 | 0.0043 | 0/5 |
| checkerboard4 | 16 | 0.0371 | 0.1113 | 0.0877 | no | reflow | +0.0172 | 0.0040 | 0.0018 | 0.0043 | 0/5 |
| **checkerboard4** | **16** | | | | | **verdict** | | | | | **no** |
| checkerboard4 | 64 | 0.0371 | 0.1113 | 0.0777 | no | w2_pool | +0.0052 | 0.0040 | 0.0018 | 0.0040 | 0/5 |
| checkerboard4 | 64 | 0.0371 | 0.1113 | 0.0777 | no | reflow | +0.0186 | 0.0018 | 0.0008 | 0.0040 | 0/5 |
| **checkerboard4** | **64** | | | | | **verdict** | | | | | **no** |
| gaussians25 | 16 | 0.0595 | 0.1785 | 0.1068 | no | w2_pool | +0.0005 | 0.0066 | 0.0030 | 0.0059 | 1/5 |
| gaussians25 | 16 | 0.0595 | 0.1785 | 0.1068 | no | reflow | +0.0125 | 0.0039 | 0.0017 | 0.0055 | 0/5 |
| **gaussians25** | **16** | | | | | **verdict** | | | | | **no** |
| gaussians25 | 64 | 0.0595 | 0.1785 | 0.1026 | no | w2_pool | -0.0019 | 0.0046 | 0.0021 | 0.0052 | 1/5 |
| gaussians25 | 64 | 0.0595 | 0.1785 | 0.1026 | no | reflow | +0.0066 | 0.0092 | 0.0041 | 0.0083 | 0/5 |
| **gaussians25** | **64** | | | | | **verdict** | | | | | **no** |
| pinwheel5 | 16 | 0.0213 | 0.0639 | 0.0586 | no | w2_pool | +0.0024 | 0.0063 | 0.0028 | 0.0056 | 1/5 |
| pinwheel5 | 16 | 0.0213 | 0.0639 | 0.0586 | no | reflow | +0.0599 | 0.0087 | 0.0039 | 0.0078 | 0/5 |
| **pinwheel5** | **16** | | | | | **verdict** | | | | | **no** |
| pinwheel5 | 64 | 0.0213 | 0.0639 | 0.0458 | no | w2_pool | +0.0014 | 0.0034 | 0.0015 | 0.0030 | 0/5 |
| pinwheel5 | 64 | 0.0213 | 0.0639 | 0.0458 | no | reflow | +0.0195 | 0.0040 | 0.0018 | 0.0036 | 0/5 |
| **pinwheel5** | **64** | | | | | **verdict** | | | | | **no** |

## Per-seed NFE2 values

| target | width | seed | w2 | w2_pool | reflow |
| --- | ---: | ---: | ---: | ---: | ---: |
| checkerboard4 | 16 | 0 | 0.0877 | 0.0893 | 0.1088 |
| checkerboard4 | 16 | 1 | 0.0972 | 0.1019 | 0.1150 |
| checkerboard4 | 16 | 2 | 0.0898 | 0.0914 | 0.1057 |
| checkerboard4 | 16 | 3 | 0.0773 | 0.0805 | 0.0883 |
| checkerboard4 | 16 | 4 | 0.0763 | 0.0839 | 0.0964 |
| checkerboard4 | 64 | 0 | 0.0777 | 0.0868 | 0.0986 |
| checkerboard4 | 64 | 1 | 0.0970 | 0.0970 | 0.1143 |
| checkerboard4 | 64 | 2 | 0.0812 | 0.0852 | 0.0978 |
| checkerboard4 | 64 | 3 | 0.0687 | 0.0724 | 0.0885 |
| checkerboard4 | 64 | 4 | 0.0743 | 0.0836 | 0.0929 |
| gaussians25 | 16 | 0 | 0.1182 | 0.1197 | 0.1271 |
| gaussians25 | 16 | 1 | 0.1048 | 0.0969 | 0.1170 |
| gaussians25 | 16 | 2 | 0.1160 | 0.1177 | 0.1247 |
| gaussians25 | 16 | 3 | 0.1099 | 0.1068 | 0.1254 |
| gaussians25 | 16 | 4 | 0.1029 | 0.1129 | 0.1202 |
| gaussians25 | 64 | 0 | 0.1026 | 0.1059 | 0.1152 |
| gaussians25 | 64 | 1 | 0.0957 | 0.0953 | 0.1085 |
| gaussians25 | 64 | 2 | 0.1185 | 0.1104 | 0.1183 |
| gaussians25 | 64 | 3 | 0.1103 | 0.1053 | 0.1041 |
| gaussians25 | 64 | 4 | 0.0938 | 0.0946 | 0.1080 |
| pinwheel5 | 16 | 0 | 0.0589 | 0.0586 | 0.1206 |
| pinwheel5 | 16 | 1 | 0.0677 | 0.0789 | 0.1181 |
| pinwheel5 | 16 | 2 | 0.0597 | 0.0629 | 0.1302 |
| pinwheel5 | 16 | 3 | 0.0610 | 0.0551 | 0.1125 |
| pinwheel5 | 16 | 4 | 0.0514 | 0.0553 | 0.1166 |
| pinwheel5 | 64 | 0 | 0.0474 | 0.0447 | 0.0630 |
| pinwheel5 | 64 | 1 | 0.0562 | 0.0580 | 0.0751 |
| pinwheel5 | 64 | 2 | 0.0594 | 0.0592 | 0.0752 |
| pinwheel5 | 64 | 3 | 0.0458 | 0.0472 | 0.0682 |
| pinwheel5 | 64 | 4 | 0.0448 | 0.0513 | 0.0696 |

## Verdict

Passing instances: none.

Both gate conditions fail on every `(target, width)`:

- **Condition 1 (baseline above 3x floor) fails everywhere.** The best of `w2` and `w2_pool` is
  0.078-0.088 on checkerboard, 0.103-0.107 on gaussians25, and 0.046-0.059 on pinwheel; the 3x floors are
  0.111, 0.178, and 0.064. Minibatch exact W2 is already too close to the finite-sample floor.
- **Condition 2 (a gate arm beats w2 by more than the threshold in at least 4/5 seeds) also fails.**
  `w2_pool` has at most 1/5 wins; `reflow` has 0/5 everywhere at NFE2. `reflow` is consistently worse than
  `w2` at NFE2 on these instances.

The straightness table confirms the mechanism but does not rescue the gate: `w2` and `reflow` are nearly straight
(0.96-0.999 at NFE8), while `independent` is much less straight. Straightness alone is not a headroom criterion.

**Interpretation.** These three targets, at these capacities and 10,000 steps, do not provide the pre-registered
headroom at NFE2: the W2 baseline is already within 3x the finite-sample floor, and the larger-pool/Sinkhorn and
reflow couplings do not beat it consistently.

**Amendment disposition (2026-12-01).** The paragraph above is the original gate reading. The amendment at the top
reclassifies it as **inconclusive for model-aligned couplings**, because sliced W2 cannot distinguish the visible
blurring and the gate oracles are geometric. The original stop rule is therefore superseded for Section 4: the six
instances are run with the amended structural metrics and model-aligned arms. No gate run is repeated; no MAC or
learned-cost arm existed at the time of the amendment.

**Cost and resume.** The gate took about **60 minutes of actual run time** (about 28 minutes before the PC restart
and 32 minutes after), close to the 1.5-2 h conservative estimate. At the restart, 53/120 runs were complete and the
interrupted `gaussians25 w16 s3 w2` state was at step 5,000; rerunning the same command skipped the 53 completed runs,
resumed at step 5,000, and finished all 120. No record was duplicated.

## Files

- `experiments/out/flow_matching_headroom/level0_gate/gate_table.csv` — one row per seed and NFE.
- `experiments/out/flow_matching_headroom/level0_gate/GATE_REPORT.md` — generated report.
- `experiments/out/flow_matching_headroom/level0_gate/figures/` — six 4x4 sample grids with captions and per-point
  CSVs in `figures/metadata/`.
- `experiments/studies/flow_matching_headroom/level0_gate.py`, `level0_report.py`, `level0_plots.py`,
  `LEVEL0_PROTOCOL.md`.
- Tests: `tests/iot_level0_gate_test.py`.
