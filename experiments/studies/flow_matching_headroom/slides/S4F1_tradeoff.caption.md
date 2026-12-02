# S4F1_tradeoff

**axes:** x = exact W2 of the arm minus that of the per-seed best baseline at NFE 4, sign flipped so right is better; y = the instance's primary metric minus the baseline's, up is better.
**instance:** checkerboard4 w16/w64, gaussians25 w16/w64; 5 seeds
**methods:** independent, MAC full, MAC top-k (λ=0.02), learned MLP 128 (p=1e-2), learned-cost control (p=1e-2); the baseline is the better of w2/w2_pool per seed.
**config:** NFE 4, 5 seeds, checkerboard4 and gaussians25 at widths 16 and 64; error bars are SEM over seeds; grey band = the frozen ±0.05 absolute threshold.
**sources:** LEVEL0_SECTION4_PER_SEED.csv, recomputed per seed; nothing taken from the report text.
**conventions:** shaded upper-right quadrant is empty; black cross is the baseline at (0, 0); the arm set and this framing were chosen after the checkerboard results, hence EXPLORATORY.
