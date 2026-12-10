# Teacher-anchor inverse-OT toy — plan-match result

**Status:** one seed, `two_moons`, teacher 10k, 1 024-point teacher-routed plan. No student/flow training was
launched after the plan-match gate failed.

## Bug found in the first anchor run

`_sinkhorn_log` in `flow_matching/headroom/cifar.py` is decorated `@torch.no_grad`. The first anchor fit therefore
received no gradient and left the diagonal weights at `[1, 1]`; the "expressivity" conclusion from that run is
**invalid**. `anchor.py` now has a differentiable `_sinkhorn_grad`; the rich plan-match below uses it.

## Plan-match (fit 512 / held-out 512)

| cost | fit top1 | held-out top1 |
| --- | ---: | ---: |
| L2 | 0.068 | 0.059 |
| Mahalanobis (full linear) | 0.090 | 0.074 |
| ARD RBF | 0.039 | 0.037 |
| small MLP (2→32→32→16) | 0.061 | 0.064 |

The cost families do not match the teacher plan: the best held-out top1 is 0.074, and the MLP is not overfitting
(fit 0.061 vs held 0.064). The teacher plan is not representable by these low-dimensional costs at this scale.

## Decision

The plan-match gate fails; no student training, no full-throttle run. This is a null for the low-dimensional
teacher-anchor compression, not evidence that inverse OT is impossible: a higher-capacity cost or a low-rank/simpler
target plan would be a different experiment.
