# nmi — pixel mutual information as a pairing cost

**Status: CURRENT (report: `reports/current/NMI_PAIRING_REPORT.md`; record absent).** The NMI row
is a labelled **reference**, not a competitor: same-subject T1/T2 slices are registered, so pixel
MI recovers the pair trivially and the benchmark is saturated.

**Question.** Can mutual information serve as a pairing cost, and does it beat whitened-DINOv2
cosine + OT or the learned cost when the true pairing is hidden?

**Protocol (all arms).** The pool is all 1000 subjects; the T1 and T2 sides are shuffled
independently, so an arm sees two unordered sets. Each arm emits a 1000×1000 cost, decoded by
Hungarian **and** exact EMD; `pair_acc` is the fraction joining the same subject. Chance is
`1/1000`.

## Entry points

| file | question |
| --- | --- |
| `run.py` | NMI vs cosine+OT vs learned, Hungarian vs EMD, 3 draws |
| `robustness.py` | is the earlier 32×32 "collapse" sample starvation? resolution × bins × noise σ |
| `two_halves.py` | cross-subject protocol: T1 from half A, T2 from half B, true partner held out |

## Run

```bash
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.t1t2.nmi.run \
  --ks 256 --ms 300 --draws 0 1 2 --solver cupdlpx

PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.real.t1t2.nmi.robustness
```

## Reports and records

- `reports/current/NMI_PAIRING_REPORT.md` — the result, the saturation argument, the scorer bug,
  the Sinkhorn sample-starvation correction, and the SSIM/PSNR discrimination check.
- `experiments/out/nmi/records.json` — **absent** from the tree; the report says so. The
  reproduction command above is the only way to regenerate it.

## Open

- `two_halves.py` is written but the T1/T2 version was not run: with the true partner never in the
  pool, `pair_acc` is ~0 for every arm by construction. SSIM/PSNR are excluded until a dataset where
  they pass the discrimination gate is used.
