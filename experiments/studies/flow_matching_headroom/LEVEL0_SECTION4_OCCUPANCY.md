# EXPLORATORY — per-region occupancy at NFE 4

> **Correction 2026-12-09 — invalid model-aligned rows.** The 2-D `mac_full`/`mac_topk` and learned-cost arms used
> `x0 - (v(x1,1)-x1)` for the `t=1` MAC error instead of `x0 + (v(x1,1)-x1)`. Their occupancy rows below are
> invalid until the 2-D arms are rerun. The baselines and all CIFAR results are unaffected. See
> `LEVEL0_SECTION4_REPORT.md`.

Chosen after seeing checkerboard results. Fractions are counts divided by all 4,096 generated samples; regions can overlap for pinwheel, so columns need not sum to one. True proportion is 1/8 per black square, 1/25 per Gaussian centre, and 1/5 per pinwheel arm.

| target | width | arm | max region | min region | true | max deviation |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| checkerboard4 | 16 | independent | 0.0942 | 0.0462 | 0.1250 | 0.0788 |
| checkerboard4 | 16 | w2 | 0.0819 | 0.0507 | 0.1250 | 0.0743 |
| checkerboard4 | 16 | w2_pool | 0.0829 | 0.0518 | 0.1250 | 0.0732 |
| checkerboard4 | 16 | mac_topk_lam002 | 0.0943 | 0.0460 | 0.1250 | 0.0790 |
| checkerboard4 | 16 | mac_topk_lam008 | 0.0947 | 0.0457 | 0.1250 | 0.0793 |
| checkerboard4 | 16 | batchot_mac_topk_lam002 | 0.0827 | 0.0510 | 0.1250 | 0.0740 |
| checkerboard4 | 16 | batchot_mac_topk_lam008 | 0.0822 | 0.0514 | 0.1250 | 0.0736 |
| checkerboard4 | 16 | mac_full | 0.0817 | 0.0541 | 0.1250 | 0.0709 |
| checkerboard4 | 16 | learned_cost_128_p1e-3 | 0.0689 | 0.0576 | 0.1250 | 0.0674 |
| checkerboard4 | 16 | learned_cost_128_p1e-2 | 0.0835 | 0.0520 | 0.1250 | 0.0730 |
| checkerboard4 | 16 | learned_cost_mlp_128_p1e-3 | 0.0886 | 0.0478 | 0.1250 | 0.0772 |
| checkerboard4 | 16 | learned_cost_mlp_128_p1e-2 | 0.0997 | 0.0462 | 0.1250 | 0.0788 |
| checkerboard4 | 16 | learned_cost_control_p1e-3 | 0.0804 | 0.0506 | 0.1250 | 0.0744 |
| checkerboard4 | 16 | learned_cost_control_p1e-2 | 0.0822 | 0.0507 | 0.1250 | 0.0743 |
| checkerboard4 | 64 | independent | 0.0982 | 0.0441 | 0.1250 | 0.0809 |
| checkerboard4 | 64 | w2 | 0.0855 | 0.0575 | 0.1250 | 0.0675 |
| checkerboard4 | 64 | w2_pool | 0.0872 | 0.0644 | 0.1250 | 0.0606 |
| checkerboard4 | 64 | mac_topk_lam002 | 0.0985 | 0.0438 | 0.1250 | 0.0812 |
| checkerboard4 | 64 | mac_topk_lam008 | 0.0987 | 0.0433 | 0.1250 | 0.0817 |
| checkerboard4 | 64 | batchot_mac_topk_lam002 | 0.0834 | 0.0593 | 0.1250 | 0.0657 |
| checkerboard4 | 64 | batchot_mac_topk_lam008 | 0.0834 | 0.0599 | 0.1250 | 0.0651 |
| checkerboard4 | 64 | mac_full | 0.1008 | 0.0645 | 0.1250 | 0.0605 |
| checkerboard4 | 64 | learned_cost_128_p1e-3 | 0.0817 | 0.0557 | 0.1250 | 0.0693 |
| checkerboard4 | 64 | learned_cost_128_p1e-2 | 0.0820 | 0.0553 | 0.1250 | 0.0697 |
| checkerboard4 | 64 | learned_cost_mlp_128_p1e-3 | 0.0912 | 0.0603 | 0.1250 | 0.0647 |
| checkerboard4 | 64 | learned_cost_mlp_128_p1e-2 | 0.0894 | 0.0393 | 0.1250 | 0.0857 |
| checkerboard4 | 64 | learned_cost_control_p1e-3 | 0.0766 | 0.0501 | 0.1250 | 0.0749 |
| checkerboard4 | 64 | learned_cost_control_p1e-2 | 0.0833 | 0.0537 | 0.1250 | 0.0713 |
| gaussians25 | 16 | independent | 0.0098 | 0.0014 | 0.0400 | 0.0386 |
| gaussians25 | 16 | w2 | 0.0081 | 0.0035 | 0.0400 | 0.0365 |
| gaussians25 | 16 | w2_pool | 0.0122 | 0.0038 | 0.0400 | 0.0362 |
| gaussians25 | 16 | mac_topk_lam002 | 0.0100 | 0.0014 | 0.0400 | 0.0386 |
| gaussians25 | 16 | mac_topk_lam008 | 0.0101 | 0.0013 | 0.0400 | 0.0387 |
| gaussians25 | 16 | batchot_mac_topk_lam002 | 0.0083 | 0.0035 | 0.0400 | 0.0365 |
| gaussians25 | 16 | batchot_mac_topk_lam008 | 0.0082 | 0.0035 | 0.0400 | 0.0365 |
| gaussians25 | 16 | mac_full | 0.0052 | 0.0009 | 0.0400 | 0.0391 |
| gaussians25 | 16 | learned_cost_128_p1e-3 | 0.0077 | 0.0035 | 0.0400 | 0.0365 |
| gaussians25 | 16 | learned_cost_128_p1e-2 | 0.0075 | 0.0036 | 0.0400 | 0.0364 |
| gaussians25 | 16 | learned_cost_mlp_128_p1e-3 | 0.0061 | 0.0022 | 0.0400 | 0.0378 |
| gaussians25 | 16 | learned_cost_mlp_128_p1e-2 | 0.0069 | 0.0038 | 0.0400 | 0.0362 |
| gaussians25 | 16 | learned_cost_control_p1e-3 | 0.0082 | 0.0041 | 0.0400 | 0.0359 |
| gaussians25 | 16 | learned_cost_control_p1e-2 | 0.0075 | 0.0036 | 0.0400 | 0.0364 |
| gaussians25 | 64 | independent | 0.0097 | 0.0020 | 0.0400 | 0.0380 |
| gaussians25 | 64 | w2 | 0.0214 | 0.0033 | 0.0400 | 0.0367 |
| gaussians25 | 64 | w2_pool | 0.0290 | 0.0030 | 0.0400 | 0.0370 |
| gaussians25 | 64 | mac_topk_lam002 | 0.0098 | 0.0020 | 0.0400 | 0.0380 |
| gaussians25 | 64 | mac_topk_lam008 | 0.0100 | 0.0019 | 0.0400 | 0.0381 |
| gaussians25 | 64 | batchot_mac_topk_lam002 | 0.0216 | 0.0033 | 0.0400 | 0.0367 |
| gaussians25 | 64 | batchot_mac_topk_lam008 | 0.0211 | 0.0034 | 0.0400 | 0.0366 |
| gaussians25 | 64 | mac_full | 0.0070 | 0.0000 | 0.0400 | 0.0400 |
| gaussians25 | 64 | learned_cost_128_p1e-3 | 0.0104 | 0.0043 | 0.0400 | 0.0357 |
| gaussians25 | 64 | learned_cost_128_p1e-2 | 0.0103 | 0.0042 | 0.0400 | 0.0358 |
| gaussians25 | 64 | learned_cost_mlp_128_p1e-3 | 0.0055 | 0.0000 | 0.0400 | 0.0400 |
| gaussians25 | 64 | learned_cost_mlp_128_p1e-2 | 0.0052 | 0.0000 | 0.0400 | 0.0400 |
| gaussians25 | 64 | learned_cost_control_p1e-3 | 0.0091 | 0.0039 | 0.0400 | 0.0361 |
| gaussians25 | 64 | learned_cost_control_p1e-2 | 0.0098 | 0.0041 | 0.0400 | 0.0359 |
