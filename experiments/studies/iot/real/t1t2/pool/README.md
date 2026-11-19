# pool — which selected pairs can be trusted?

**Status: CURRENT (confidence section revised 2026-10-26; result folded into
`REAL_PAIRS_REPORT`).** The generating records were never committed.

**Question.** Given a fixed held-out pool and a cost, the coupling returns one partner per row.
At what **coverage** is that choice reliable? The study compares two label-free confidence scores:
`mutual_nn` (row and column argmin agree) and `margin` (the smaller of the row/column best-vs-second
gap), for cosine and for a learned diagonal `θ`.

**Assertion.** `P@100% == matching_hit`; if it fails, the scoring index is wrong (this was a real
bug: shuffled column ids instead of `argsort(perm)`).

## Entry point and run

```bash
PYTHONPATH=. .venv/bin/python -u -m iot_experiments.studies.real.t1t2.pool.run \
  --ks 256 --ms 100 300 --draws 0 1 2
```

`run.py` is the whole study. It writes to `experiments/out/pool/` (git-ignored).

## Report

The result is §5 of `reports/current/REAL_PAIRS_REPORT.md`. In short: the **margin** score is the
usable operating point, the earlier "no confidence signal" reading was a scorer bug, and `R@1` is
**not** interchangeable with `matching_hit` because per-row ranking is capped by hubness. The
coverage table and the exact values live in the report.

## Open

- Whether the same holds at other resolutions and on a genuinely unpaired pool (`REAL_PAIRS_REPORT`
  §7).
- The record is absent from the tree; see the report's provenance gap.
