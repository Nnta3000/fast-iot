# MacTime_plan_convergence

Instances: checkerboard4, gaussians25; widths: [16, 64]; seed: 0.

Method: 10,000-step 2-D `mac_full` evaluation EMA; fixed pool of 128 points; `B x B` MAC cost on a uniform trapezoid grid; Sinkhorn `reg=0.1`, 300 iterations (solid) and exact EMD (dashed).

Axes: x = number of time points K (2, 4, 8, 16; log2); left y = total variation against the K=16 plan of the same solver; right y = top-1 column agreement against that plan. K=16 is the reference, so its TV is 0 and its top-1 agreement is 1 by construction.

Sources: `experiments/out/flow_matching_headroom/mac_time/records.json`; one row per plotted point in `experiments/figures/metadata/MacTime_plan_convergence.csv`. The PNG is regenerable from the committed script at `experiments/figures/out/MacTime_plan_convergence.png`.

Conventions: solid line and circles = Sinkhorn; dashed line and squares = EMD; one colour per instance/width. No takeaway is encoded in the caption.
