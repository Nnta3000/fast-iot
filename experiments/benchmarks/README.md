# benchmarks — frozen cross-method instances

**Status: CURRENT for the contract and the frozen instances; the measurements are wherever the
report says they are.** `PROTOCOL.md` is the authority for the instance generator, the noisy-plan
constructor, the metrics and the decision rules. This README is only the directory map.

**What belongs here.** Code that defines a *frozen* instance or runs a cross-method comparison on
one. It is not a study: a study asks a scientific question and lives in `studies/`. The benchmark
exists so two methods (exact loop vs gradient/entropic) see byte-identical instances.

## Files

| file | role |
| --- | --- |
| `PROTOCOL.md` | the frozen contract: generator, clean/noisy regimes, metrics, tuning discipline |
| `instances.py` | `build_instance` / `build_noisy_instance`; raises if the ground-truth plan does not certify |
| `noisy.py` | the sampled-plan constructor (noise multipliers 5/20/100) |
| `runner.py` | the gradient (entropic-θ) arm |
| `evaluate.py` | offline metrics `G` and `R` (POT only, never inside a timed section) |
| `checkpoint.py` | the `iot-benchmark-run-v1` snapshots |
| `harder_benchmark.py`, `hard_instances.py`, `lowrank.py` | harder LP families and low-rank instances |
| `exact_subgradient.py` | the exact-subgradient arm |
| `hello_scan_benchmark.py`, `hello_solver_benchmark.py`, `cupdlpx_master_benchmark.py` | backend micro-benchmarks |
| `legacy_reference.py` | the frozen pre-refactor generator, kept so the test can compare byte-for-byte |
| `jobs/` | server job lists (e.g. `brenier_ladder.txt`) |

## Run

```bash
# the exact arm imports the solver; the gradient arm is this package
PYTHONPATH=. .venv/bin/python -m iot_experiments.benchmarks.runner --help
PYTHONPATH=. .venv/bin/python -m iot_experiments.benchmarks.cupdlpx_master_benchmark --help
```

## Records

Benchmark output goes to `experiments/benchmarks/out/` (git-ignored, and server-side for the
A100 runs). The committed exception is `experiments/out/records/`. The frozen benchmark's clean
and noisy tables are in `reports/superseded/BENCHMARK_EXACT_REPORT.md` (historical CPU path); GPU
path results are in `reports/current/SERVER_TESTS_REPORT.md`.

## Rules that come from `PROTOCOL.md`

- `K = 8`, `numItermax = 2_000_000`; evaluation seeds `0–9`, tuning seeds `1000–1004`.
- Hyperparameters are frozen on tuning seeds before evaluation; no per-instance tuning.
- A zero empirical marginal is dropped and recorded, not smoothed.
- `G` and `R` are reported raw and normalised; θ matrices are never compared directly.
- `R` is the metric to trust on noisy plans.
