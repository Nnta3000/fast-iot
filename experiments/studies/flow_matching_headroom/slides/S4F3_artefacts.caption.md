# S4F3_artefacts

**axes:** no axes: each panel is a 2-D sample cloud; grey = the true target, colour = the arm's generated samples.
**instance:** checkerboard4 w16/w64, gaussians25 w16/w64; 5 seeds
**methods:** independent, best baseline (w2_pool), MAC full, learned MLP 128 (p=1e-2).
**config:** checkerboard4 w16, seed 0, 1,024 generated points per panel, NFE 1/2/4/8; coordinates are the saved ones, no resampling.
**sources:** slides/S4F3_coordinates_checkerboard4_w16.csv (tracked per-point x, y, generated once by this script from the saved checkpoints).
**conventions:** callouts name the visible artefact only; metric values for the same panel are in LEVEL0_SECTION4_PER_SEED.csv and in this figure's CSV.
