# Post-gaussians stopping rule

For each model-aligned arm and width, count seeds where the arm improves at least one of in-support or coverage **and** exact W2 over the per-seed best of `w2`/`w2_pool`, at NFE4, both strictly >0. The rule says stop if no arm reaches 3/5 on either width. Control arms are diagnostics, not candidate methods, and are excluded from this check.

| target | width | arm | struct improved | exact improved | both |
| --- | ---: | --- | ---: | ---: | ---: |
| checkerboard4 | 16 | mac_topk_lam002 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | mac_topk_lam008 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | batchot_mac_topk_lam002 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | batchot_mac_topk_lam008 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | mac_full | 3/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | learned_cost_128_p1e-3 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | learned_cost_128_p1e-2 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | learned_cost_mlp_128_p1e-3 | 2/5 | 0/5 | 0/5 |
| checkerboard4 | 16 | learned_cost_mlp_128_p1e-2 | 5/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | mac_topk_lam002 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | mac_topk_lam008 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | batchot_mac_topk_lam002 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | batchot_mac_topk_lam008 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | mac_full | 4/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | learned_cost_128_p1e-3 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | learned_cost_128_p1e-2 | 0/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | learned_cost_mlp_128_p1e-3 | 1/5 | 0/5 | 0/5 |
| checkerboard4 | 64 | learned_cost_mlp_128_p1e-2 | 3/5 | 0/5 | 0/5 |
| gaussians25 | 16 | mac_topk_lam002 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 16 | mac_topk_lam008 | 1/5 | 0/5 | 0/5 |
| gaussians25 | 16 | batchot_mac_topk_lam002 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 16 | batchot_mac_topk_lam008 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 16 | mac_full | 1/5 | 0/5 | 0/5 |
| gaussians25 | 16 | learned_cost_128_p1e-3 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 16 | learned_cost_128_p1e-2 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 16 | learned_cost_mlp_128_p1e-3 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 16 | learned_cost_mlp_128_p1e-2 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 64 | mac_topk_lam002 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 64 | mac_topk_lam008 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 64 | batchot_mac_topk_lam002 | 0/5 | 1/5 | 0/5 |
| gaussians25 | 64 | batchot_mac_topk_lam008 | 0/5 | 1/5 | 0/5 |
| gaussians25 | 64 | mac_full | 0/5 | 0/5 | 0/5 |
| gaussians25 | 64 | learned_cost_128_p1e-3 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 64 | learned_cost_128_p1e-2 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 64 | learned_cost_mlp_128_p1e-3 | 0/5 | 0/5 | 0/5 |
| gaussians25 | 64 | learned_cost_mlp_128_p1e-2 | 0/5 | 0/5 | 0/5 |

**Stopping-rule outcome:** no arm reaches 3/5 on either width; the rule says STOP the toy study.
