# S4F4_cifar_fid

**axes:** x = Euler NFE (log, learned/control nudged by ±2 % for visibility); y = FID, lower is better.
**methods:** w2_mb, reflow_ref, mac_full, learned_diag (p=1e-2), diag control.
**config:** CIFAR-10, 50k steps, 3 seeds, mean ± sd; NFE 4 marked.
**sources:** records.json of each cifar_* arm in the 2026-12-10 server run (commit 853e73f).
**conventions:** learned_diag and its control differ only in the error-matrix permutation; the NFE-4 gap is inside the seed sd.
