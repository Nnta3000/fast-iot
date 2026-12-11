# S4F3_artefacts

**axes:** sample clouds: grey = true target, colour = generated samples.
**methods:** independent, best baseline (w2_pool), learned diag (p=1e-2), diag control (p=1e-2). The invalid mac row is removed; the learned MLP checkpoint no longer exists on this branch.
**config:** checkerboard4 w16, seed 0, 1,024 points, NFE 1/2/4/8; baseline checkpoints retrained at the current commit, learned arms from the 2026-12-10 battery.
**sources:** slides/S4F3_coordinates_checkerboard4_w16.csv (tracked per-point coordinates).
**conventions:** callouts name only visible structures; learned diag and its control are visually indistinguishable at these NFE.
