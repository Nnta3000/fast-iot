# cost_recovery_2d — exact vs Sinkhorn recovery (Item 1)

**Status: complete, 2026-12-04.** 2-D points, n=100, 20 instances per cell; Family A Mahalanobis
(trace-1, rank 3), Family B six distance powers (rank 6); observed exact and Sinkhorn plans at
eps ∈ {0.01,0.1,1,10}; E1 exact regret, E2 entropic regret with the true eps. 1,260 fits in 48 min.

Run:
```bash
python -m experiments.studies.iot.synthetic.cost_recovery_2d.run --instances 20
python -m experiments.studies.iot.synthetic.cost_recovery_2d.analyse
```

The frozen preregistration is `PREREG.md`; the report is `ITEM1_REPORT.md`, the per-instance table
`ITEM1_PER_INSTANCE.csv`, and the error-vs-eps figure `ITEM1_error_vs_eps.png`.
