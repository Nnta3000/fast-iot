# dutch_marriage — a sanity check of relaxed inverse OT on DHS matching data

**Status: SANITY CHECK, NEGATIVE on held-out prediction. Not a reproduction of RIOT and not a result about the exact max-margin method.**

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
