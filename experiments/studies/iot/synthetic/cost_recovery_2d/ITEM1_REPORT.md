# Item 1 — exact vs Sinkhorn cost recovery

n=100; 20 instances per cell; Family A Mahalanobis (rank 3, trace-1), Family B six distance powers (rank 6); 2-D points, non-uniform Dirichlet marginals. Recovered footnote rule: cost<0.05, fresh plan cost<0.05, and Family B selects the true member.

## Error vs eps

| family | observation | estimator | eps | n | cost error | plan cost (fresh) | plan error (obs) | recovered |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | exact | E1 | — | 20 | 0.006±0.001 | 0.000±0.000 | 0.000 | 1.00 |
| A | sinkhorn | E1 | 0.01 | 20 | 0.024±0.003 | 0.000±0.000 | 0.049 | 1.00 |
| A | sinkhorn | E1 | 0.1 | 20 | 0.129±0.011 | 0.016±0.003 | 0.160 | 0.00 |
| A | sinkhorn | E1 | 1 | 20 | 0.322±0.020 | 0.246±0.041 | 0.289 | 0.00 |
| A | sinkhorn | E1 | 10 | 20 | 0.460±0.044 | 0.171±0.026 | 0.071 | 0.00 |
| A | sinkhorn | E2 | 0.01 | 20 | 0.000±0.000 | -0.000±0.000 | 0.000 | 1.00 |
| A | sinkhorn | E2 | 0.1 | 20 | 0.000±0.000 | 0.000±0.000 | 0.000 | 1.00 |
| A | sinkhorn | E2 | 1 | 20 | 0.000±0.000 | 0.000±0.000 | 0.000 | 1.00 |
| A | sinkhorn | E2 | 10 | 20 | 0.000±0.000 | 0.000±0.000 | 0.000 | 1.00 |
| B | exact | E1 | — | 120 | 0.000±0.000 | -0.000±0.000 | 0.000 | 1.00 |
| B | sinkhorn | E1 | 0.01 | 120 | 0.518±0.028 | 0.041±0.004 | 0.151 | 0.17 |
| B | sinkhorn | E1 | 0.1 | 120 | 0.482±0.028 | 0.110±0.046 | 0.024 | 0.15 |
| B | sinkhorn | E1 | 1 | 120 | 0.501±0.027 | 0.292±0.100 | 0.003 | 0.12 |
| B | sinkhorn | E1 | 10 | 120 | 0.506±0.028 | 0.326±0.112 | 0.000 | 0.12 |
| B | sinkhorn | E2 | 0.01 | 120 | 0.000±0.000 | 0.000±0.000 | 0.000 | 1.00 |
| B | sinkhorn | E2 | 0.1 | 120 | 0.000±0.000 | 0.000±0.000 | 0.000 | 1.00 |
| B | sinkhorn | E2 | 1 | 120 | 0.000±0.000 | 0.000±0.000 | 0.000 | 1.00 |
| B | sinkhorn | E2 | 10 | 120 | 0.000±0.000 | 0.000±0.000 | 0.000 | 1.00 |

## Family B member selection

| estimator | p | observation | eps | selected true | selected member |
| --- | ---: | --- | ---: | ---: | --- |
| E1 | 0.5 | exact | — | 1.00 | 0.00 |
| E1 | 0.5 | sinkhorn | 0.01 | 0.05 | 4.75 |
| E1 | 0.5 | sinkhorn | 0.1 | 0.20 | 4.00 |
| E1 | 0.5 | sinkhorn | 1 | 0.20 | 4.00 |
| E1 | 0.5 | sinkhorn | 10 | 0.20 | 4.00 |
| E1 | 1 | exact | — | 1.00 | 1.00 |
| E1 | 1 | sinkhorn | 0.01 | 0.00 | 5.00 |
| E1 | 1 | sinkhorn | 0.1 | 0.00 | 4.25 |
| E1 | 1 | sinkhorn | 1 | 0.00 | 4.00 |
| E1 | 1 | sinkhorn | 10 | 0.00 | 4.00 |
| E1 | 1.5 | exact | — | 1.00 | 2.00 |
| E1 | 1.5 | sinkhorn | 0.01 | 0.00 | 5.00 |
| E1 | 1.5 | sinkhorn | 0.1 | 0.00 | 4.25 |
| E1 | 1.5 | sinkhorn | 1 | 0.00 | 4.00 |
| E1 | 1.5 | sinkhorn | 10 | 0.00 | 4.00 |
| E1 | 2 | exact | — | 1.00 | 3.00 |
| E1 | 2 | sinkhorn | 0.01 | 0.00 | 5.00 |
| E1 | 2 | sinkhorn | 0.1 | 0.00 | 4.75 |
| E1 | 2 | sinkhorn | 1 | 0.00 | 4.00 |
| E1 | 2 | sinkhorn | 10 | 0.00 | 4.00 |
| E1 | 3 | exact | — | 1.00 | 4.00 |
| E1 | 3 | sinkhorn | 0.01 | 0.00 | 5.00 |
| E1 | 3 | sinkhorn | 0.1 | 0.00 | 4.75 |
| E1 | 3 | sinkhorn | 1 | 0.00 | 4.00 |
| E1 | 3 | sinkhorn | 10 | 0.00 | 4.00 |
| E1 | 4 | exact | — | 1.00 | 5.00 |
| E1 | 4 | sinkhorn | 0.01 | 1.00 | 5.00 |
| E1 | 4 | sinkhorn | 0.1 | 0.95 | 4.75 |
| E1 | 4 | sinkhorn | 1 | 0.80 | 4.00 |
| E1 | 4 | sinkhorn | 10 | 0.80 | 4.00 |
| E2 | 0.5 | sinkhorn | 0.01 | 1.00 | 0.00 |
| E2 | 0.5 | sinkhorn | 0.1 | 1.00 | 0.00 |
| E2 | 0.5 | sinkhorn | 1 | 1.00 | 0.00 |
| E2 | 0.5 | sinkhorn | 10 | 1.00 | 0.00 |
| E2 | 1 | sinkhorn | 0.01 | 1.00 | 1.00 |
| E2 | 1 | sinkhorn | 0.1 | 1.00 | 1.00 |
| E2 | 1 | sinkhorn | 1 | 1.00 | 1.00 |
| E2 | 1 | sinkhorn | 10 | 1.00 | 1.00 |
| E2 | 1.5 | sinkhorn | 0.01 | 1.00 | 2.00 |
| E2 | 1.5 | sinkhorn | 0.1 | 1.00 | 2.00 |
| E2 | 1.5 | sinkhorn | 1 | 1.00 | 2.00 |
| E2 | 1.5 | sinkhorn | 10 | 1.00 | 2.00 |
| E2 | 2 | sinkhorn | 0.01 | 1.00 | 3.00 |
| E2 | 2 | sinkhorn | 0.1 | 1.00 | 3.00 |
| E2 | 2 | sinkhorn | 1 | 1.00 | 3.00 |
| E2 | 2 | sinkhorn | 10 | 1.00 | 3.00 |
| E2 | 3 | sinkhorn | 0.01 | 1.00 | 4.00 |
| E2 | 3 | sinkhorn | 0.1 | 1.00 | 4.00 |
| E2 | 3 | sinkhorn | 1 | 1.00 | 4.00 |
| E2 | 3 | sinkhorn | 10 | 1.00 | 4.00 |
| E2 | 4 | sinkhorn | 0.01 | 1.00 | 5.00 |
| E2 | 4 | sinkhorn | 0.1 | 1.00 | 5.00 |
| E2 | 4 | sinkhorn | 1 | 1.00 | 5.00 |
| E2 | 4 | sinkhorn | 10 | 1.00 | 5.00 |

## Double-centred ranks

- Family A: **3** feature columns (dx², dxdy, dy²), rank 3; trace normalization leaves two effective shape parameters.
- Family B: **6** distance-power columns, rank 6; no identical pair.

## Notes

- Family B optimiser starts at the uniform simplex point and each of the six vertices; this is a global multi-start, not knowledge of the generating vertex.
- Exact observations are E1-only (E2 needs a true eps).
- No CIFAR, learned neural cost, or threshold tuning is involved.
