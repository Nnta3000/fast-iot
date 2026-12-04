# PREREG — 2-D exact vs Sinkhorn cost recovery

Frozen before any fit, 2026-12-04.

- n=100, 2-D points, 20 instances per cell, a,b ~ Dirichlet(1) non-uniform; the same 20 (points, marginals) are
  reused across costs and eps. Fresh counterfactual marginals a',b' are independent Dirichlet draws.
- Family A: symmetric 2x2 PSD W, trace(W)=1; cost (x-y)^T W (x-y). Three feature columns
  (dx^2, dx*dy, dy^2), rank 3; trace normalization removes the scale gauge.
- Family B: ||x-y||^p for p in {0.5,1,1.5,2,3,4}; each feature column scaled to unit Frobenius norm; theta on the
  6-simplex; the truth is the one-hot member.
- Observations: exact `ot.emd`; Sinkhorn at eps in {0.01,0.1,1,10}, log-domain, no clipping beyond non-negativity.
- E1: `argmin_theta <c(theta), pi_hat> - OT(c(theta))`, exact OT. E2: same with
  `OT_eps(c)=min_pi <c,pi> + eps KL(pi||a b)`, using the true eps.
- Metrics: counterfactual exact plan error on (a',b') (Frobenius and excess cost under the true cost), observation
  plan error under the same solver/eps, and double-centred cost error after the optimal positive scale.
- "Recovered" footnote: `cost_rel_scaled < 0.05` AND `plan_cost_rel_fresh < 0.05`; Family B also requires the
  selected simplex vertex to be the generating one. This is a diagnostic footnote; the primary output is the
  error-vs-eps curve.
- Optimiser: Family B SLSQP on the simplex from the uniform point and each of the six vertices; Family A L-BFGS-B on
  the Cholesky factor from identity plus one deterministic random start. No threshold or start is changed after
  seeing results.
- Negatives are reported with the same prominence; no CIFAR, no learned neural cost.
