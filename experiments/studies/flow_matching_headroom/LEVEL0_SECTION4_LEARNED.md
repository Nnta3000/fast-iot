# EXPLORATORY — learned-cost diagnostics

> **Correction 2026-12-09 — invalid model-aligned rows.** The 2-D learned-cost arms used `x0 - (v(x1,1)-x1)` for
> the `t=1` MAC error instead of `x0 + (v(x1,1)-x1)`. The diagnostics below are invalid until the 2-D arms are
> rerun. The baselines and all CIFAR results are unaffected. See `LEVEL0_SECTION4_REPORT.md`.

Chosen after seeing checkerboard results. `start` is the identity-initialised cost; `end` is the final saved cost. **The running code did not save a mid-training cost snapshot**, so the requested middle value is N/A rather than fabricated. Drift is the identity penalty; entropy is normalised by log(128²); agreement is the sampled-pair match to exact W2 on the same 128-point pool.

| target | width | arm | penalty | drift mean | drift final | entropy start | entropy mean | entropy final | agreement start | agreement end |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| checkerboard4 | 16 | learned_cost_128_p1e-3 | linear | 2.8900 | 3.3594 | 0.8136 | 0.8311 | 0.8373 | 0.1062 | 0.0570 |
| checkerboard4 | 16 | learned_cost_128_p1e-2 | linear | 0.5423 | 0.6145 | 0.8136 | 0.8230 | 0.8275 | 0.1062 | 0.0984 |
| checkerboard4 | 16 | learned_cost_mlp_128_p1e-3 | mlp | 4.6542 | 5.4723 | 0.8136 | 0.8299 | 0.8236 | 0.1062 | 0.0281 |
| checkerboard4 | 16 | learned_cost_mlp_128_p1e-2 | mlp | 1.1647 | 1.6420 | 0.8136 | 0.8180 | 0.8176 | 0.1062 | 0.0422 |
| checkerboard4 | 16 | learned_cost_control_p1e-3 | control | 0.2936 | 0.2355 | 0.8136 | 0.8139 | 0.8138 | 0.1062 | 0.0938 |
| checkerboard4 | 16 | learned_cost_control_p1e-2 | control | 0.0967 | 0.0821 | 0.8136 | 0.8131 | 0.8133 | 0.1062 | 0.1141 |
| checkerboard4 | 64 | learned_cost_128_p1e-3 | linear | 2.7842 | 3.0565 | 0.8136 | 0.8305 | 0.8340 | 0.1062 | 0.0820 |
| checkerboard4 | 64 | learned_cost_128_p1e-2 | linear | 0.5711 | 0.5995 | 0.8136 | 0.8234 | 0.8248 | 0.1062 | 0.0898 |
| checkerboard4 | 64 | learned_cost_mlp_128_p1e-3 | mlp | 4.5351 | 5.8817 | 0.8136 | 0.8238 | 0.8195 | 0.1062 | 0.0227 |
| checkerboard4 | 64 | learned_cost_mlp_128_p1e-2 | mlp | 1.3774 | 2.1102 | 0.8136 | 0.8162 | 0.8171 | 0.1062 | 0.0344 |
| checkerboard4 | 64 | learned_cost_control_p1e-3 | control | 0.3315 | 0.3977 | 0.8136 | 0.8146 | 0.8171 | 0.1062 | 0.0672 |
| checkerboard4 | 64 | learned_cost_control_p1e-2 | control | 0.0996 | 0.0936 | 0.8136 | 0.8131 | 0.8142 | 0.1062 | 0.1195 |
| gaussians25 | 16 | learned_cost_128_p1e-3 | linear | 4.2773 | 5.0312 | 0.8147 | 0.8121 | 0.8143 | 0.0922 | 0.0992 |
| gaussians25 | 16 | learned_cost_128_p1e-2 | linear | 0.9767 | 1.1306 | 0.8147 | 0.8119 | 0.8144 | 0.0922 | 0.0891 |
| gaussians25 | 16 | learned_cost_mlp_128_p1e-3 | mlp | 4.1414 | 5.4983 | 0.8147 | 0.8150 | 0.8161 | 0.0922 | 0.0445 |
| gaussians25 | 16 | learned_cost_mlp_128_p1e-2 | mlp | 1.0108 | 1.6042 | 0.8147 | 0.8137 | 0.8155 | 0.0922 | 0.0547 |
| gaussians25 | 16 | learned_cost_control_p1e-3 | control | 0.3031 | 0.3962 | 0.8147 | 0.8130 | 0.8162 | 0.0922 | 0.0555 |
| gaussians25 | 16 | learned_cost_control_p1e-2 | control | 0.0974 | 0.0855 | 0.8147 | 0.8120 | 0.8140 | 0.0922 | 0.1109 |
| gaussians25 | 64 | learned_cost_128_p1e-3 | linear | 4.4367 | 5.2910 | 0.8147 | 0.8120 | 0.8146 | 0.0922 | 0.1055 |
| gaussians25 | 64 | learned_cost_128_p1e-2 | linear | 1.0357 | 1.2032 | 0.8147 | 0.8119 | 0.8147 | 0.0922 | 0.0992 |
| gaussians25 | 64 | learned_cost_mlp_128_p1e-3 | mlp | 4.6879 | 6.5142 | 0.8147 | 0.8136 | 0.8182 | 0.0922 | 0.0359 |
| gaussians25 | 64 | learned_cost_mlp_128_p1e-2 | mlp | 1.2440 | 2.0936 | 0.8147 | 0.8126 | 0.8170 | 0.0922 | 0.0437 |
| gaussians25 | 64 | learned_cost_control_p1e-3 | control | 0.2758 | 0.3066 | 0.8147 | 0.8127 | 0.8146 | 0.0922 | 0.0742 |
| gaussians25 | 64 | learned_cost_control_p1e-2 | control | 0.0941 | 0.0873 | 0.8147 | 0.8120 | 0.8151 | 0.0922 | 0.0953 |
