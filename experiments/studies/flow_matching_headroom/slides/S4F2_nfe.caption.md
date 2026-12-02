# S4F2_nfe

**axes:** x = number of Euler steps (NFE, log scale); top row = the instance's primary metric, bottom row = exact W2; higher is better in the top row, lower in the bottom row.
**instance:** checkerboard4 w16/w64, gaussians25 w16/w64; 5 seeds
**methods:** independent, per-seed best baseline, MAC full, learned MLP 128 (p=1e-2); one colour per arm, identical across all three figures.
**config:** 5 seeds, mean ± SEM; dashed vertical line at NFE 4, where the frozen verdict was made.
**sources:** LEVEL0_SECTION4_PER_SEED.csv (all five NFEs present for every plotted arm).
**conventions:** NFE 4 is the frozen decision point; the other NFE columns are EXPLORATORY. gaussians25 coverage falls for every model-aligned arm at every NFE.
