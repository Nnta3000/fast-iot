# dutch_marriage — a sanity check of relaxed inverse OT on DHS matching data

**Status: CURRENT — canonical study report, negative sanity check (2026-12-07).** This is not a
reproduction of RIOT and not a result about the exact max-margin method.

## Question

The Dutch Household Survey (DHS) marriage sample gives an empirical 50 x 50 matching matrix between
male and female types. Does our relaxed (minimum-regret) inverse-OT fit recover a cost that predicts
held-out matches better than simple baselines?

## Data

- Source: the RIOT repository,
  `https://github.com/ruilin-li/Learning-to-Match-via-Inverse-Optimal-Transport`, file
  `DHS data/normalized/normalized.csv` (Dutch Household Survey marriage sample).
- 2,457 male/female couples; each person has 11 normalised traits (education, height, weight, health
  and seven personality items).
- We cluster each sex separately into 50 types with `scipy.cluster.vq.kmeans2(minit="++", seed=0)`
  and form the 50 x 50 empirical matching matrix. This is **not** RIOT's sklearn KMeans run; it is a
  deterministic stand-in with the same dimensions.

The data are **not** committed. Pass the CSV with `--data`.

## Method

The RIOT cost is bilinear, `C(A) = -U0^T A V0`, with `U0, V0` the 11 x 50 type centroids. We fit a
**nonnegative** `A` (the relaxed-loop repair path requires a simplex), so

```
A >= 0,  sum(A) = 1,   theta = vec(A),
Phi_ij,kl = -U0[k,i] V0[l,j],   C_ij(theta) = sum_kl theta_kl Phi_ij,kl.
```

We use the relaxed minimum-regret loop (`solve_inverse_ot_regret`) with HiGHS and no pruning. This
is deliberately **not** the exact max-margin loop: the DHS matrix is noisy, not an exactly optimal
plan.

Evaluation follows the RIOT 5-fold protocol in spirit: fit `A` on four folds of couples, then solve
forward exact OT with the fitted cost for the test fold's marginals and compare with the held-out
matching matrix. Baselines: squared-Euclidean OT on the 11-d centroids, and independent coupling
(outer product of the test marginals). Metrics: RMSE and MAE.

## Protocol

| item | value |
|---|---|
| instance | DHS marriage sample, 2,457 couples, 50 types per sex, 11 traits |
| clustering | `scipy.cluster.vq.kmeans2(minit="++", seed=0, iter=50)`, 50 clusters per sex |
| cost family | `C(A) = -U0^T A V0`, `A >= 0`, `sum(A) = 1`, `K = 121` |
| fit | relaxed minimum-regret loop, `solve_inverse_ot_regret`, HiGHS, no pruning, `max_iterations=100` |
| folds | 5 contiguous folds of couples |
| forward | exact OT (`ot.emd`) on the test-fold marginals |
| metrics | RMSE and MAE against the normalised test matrix |

## Why this is the expected negative

Exact inverse OT asks for a cost under which the **observed** plan is exactly optimal. The DHS matrix
is an empirical count table: it has sampling zeros, noisy cells and marginals that are themselves
estimated. **Hypothesis, not tested here:** there is generally no cost in this family — and no cost
at all — for which it is exactly optimal; the exact max-margin master would be infeasible, or return
`delta = 0`, because the equality constraints on the support cannot all be met. We did not run that
loop; the sentence is an interpretation of the data, not a measurement.

The relaxed loop replaces infeasibility with "minimise the regret on the observed plan." On a noisy
plan that is a licence to fit the noise: the full-data fit reaches regret `5.45e-5` while held-out
prediction is worse than the independent baseline. The task is also marginal-dominated: independent
coupling is already at RIOT's reported level. **Interpretation:** this is a data/objective mismatch,
not a solver failure.

## Run

```bash
python -m experiments.studies.iot.real.dutch_marriage.run \
  --data /path/to/normalized.csv --tag sanity
```

## Result (seed 0, 50 types, 5 folds)

| arm | RMSE (mean ± sd) | MAE (mean ± sd) |
|---|---:|---:|
| independent coupling | **0.000943 ± 0.000025** | **0.000609 ± 0.000008** |
| squared-Euclidean OT | 0.002530 ± 0.000126 | 0.000744 ± 0.000026 |
| relaxed inverse OT (nonnegative A) | 0.002668 ± 0.000087 | 0.000794 ± 0.000014 |

Full-data fit: regret `9.04e-5`, full regret `5.45e-5`, `A_max = 0.896`, 61 nonzero entries. The
fitted plan reproduces the training matrix almost optimally in the regret sense, but the held-out
prediction is worse than both baselines.

Reference: RIOT's IBCD row reports RMSE `0.00091`, MAE `0.00057`; random `0.00111 / 0.00073`;
PMF `0.00334 / 0.00244`. The independent coupling here (`0.000943 / 0.000609`) is essentially the
same as RIOT's best row, so the DHS matching signal is dominated by the marginals.

## What this does and does not show

- **Shows:** on this empirical DHS matrix, a nonnegative bilinear cost fitted by relaxed inverse OT
  does not improve held-out prediction over independent coupling or squared-Euclidean OT; the
  independent baseline is already at RIOT's reported level.
- **Does not show:** that RIOT's method fails. RIOT fits an unconstrained `A` with entropic OT and
  sklearn KMeans; our nonnegative restriction, exact forward OT, and scipy clustering differ. It also
  does not test the exact max-margin formulation, which is inapplicable to a noisy plan.
- The full-fit regret is small while held-out prediction is worse: this is the expected overfit to a
  noisy empirical plan, not evidence that the solver is broken.

## Reproduce

`experiments/out/dutch_marriage/sanity/records.json` and `run.log` are git-ignored outputs from the
run above.
