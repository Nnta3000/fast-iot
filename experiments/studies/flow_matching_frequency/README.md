# flow_matching_frequency — E2 toy, instrumented for E3

**Status: E2 toy run complete; both gates fail (2026-12).** This study tests whether a fixed linear
frequency-weighted W2 cost improves noise-to-image coupling over pixel W2, and saves the couplings and
sample clouds so E3's `D1`/`D2` diagnostics can be computed from the same runs.

It is **not** E1, not a learned cost, and not a CIFAR run.

## Data

Synthetic 2-D Gaussian random fields on an 8×8 (`d=64`) or 16×16 (`d=256`) grid, with a radial power
spectrum `(1+(k/k0)^2)^(-beta/2)` at `beta=2.5`; the negative case is i.i.d. Gaussian white noise
(`beta=0`, `d=64`). Training 8,192 fields; test 2,048.

## Arms

`independent`, `pixel_w2` at pool 128/256, low-pass W2 at radial cutoffs 0.25/0.50/0.75 and pool
128/256, high-pass, random projection of the low-pass rank, and whitened pixel cost. Exact EMD is
used on the pool; the flow trains on 128 pairs. 5 seeds, 5,000 steps, MLP width 128, batch 128.

## Metrics and gates

- Quality: exact W2 on 512 generated vs 512 fresh fields, at NFE 1/2/4/8; sliced W2 secondary;
  straightness.
- E2 gate: a low-pass arm improves exact W2 over the same-pool pixel W2 by more than
  `max(2 SEM, 5% of pixel)` in at least 4/5 seeds on a structured instance, and no low-pass arm does
  so on the white-noise negative.
- E3: correlate `D1` (conditional velocity-target variance), `D2` (one-step landing W2²) and raw
  transport cost with exact W2 at NFE 4 across the 15 couplings. A diagnostic counts as informative
  only if it beats transport cost by more than 0.10 in |Spearman| on a structured instance.
- Every run saves `plan.npz` (coupling) and `samples.npz` (NFE 1/2/4/8), plus `records.json` and
  `done.json`.

## Commands

```bash
python -m experiments.studies.flow_matching_frequency.toy --run
python -m experiments.studies.flow_matching_frequency.toy --analyse
```

Outputs: `experiments/out/flow_matching_frequency/`. The report is `E2_E3_REPORT.md`.
