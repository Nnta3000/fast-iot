# Generative-modelling library — specification

**Status: design, 2026-12-10.** This document is the contract for `src/flow_matching/`. It exists
because the same mechanisms were copied into `studies/flow_matching`, `studies/flow_matching_headroom`
and `studies/flow_matching_cost_learning`; three MAC implementations and two training loops drifted
and produced invalid server runs. The library has one implementation of each mechanism; studies
provide configurations and analysis only.

**Scope.** This is **forward generative modelling**: flow matching (couplings, velocity trainers,
ODE sampling), one-step drifting (kernel field, generator trainer, one forward pass) and one-step
MeanFlow (two-time x/u model, JVP trainer, one forward pass), not inverse OT. It does not import
`iot`, does not modify `src/iot/**`, and does not replace any existing study until a migrated path
reproduces the old numbers on a fixed seed.

---

## 1. Goals and non-goals

### Goals

1. One implementation of the MAC cost: a literal `mac_cost_direct` for tests and a factorized
   `mac_cost_fast` for production, with a parity test.
2. One pair-sampling path: every coupling returns a `PairBatch`; every trainer consumes it.
3. Trainer, dataset, coupling, model and metric are independently replaceable.
4. Arms are **configuration values** (name + component configs + overrides), never subclasses.
5. A single experiment layer composes components and owns output paths, seeds, checkpointing and
   logging.
6. Structured, append-only records plus an optional live view (TensorBoard); the filesystem is the
   source of truth.
7. Every mechanism has a unit test; every cross-component claim has an integration test.

### Non-goals

- No change to `src/iot/**`, `src/hello_ot/**`, or the inverse-OT solver.
- No claim that flow-matching results say anything about inverse OT.
- No hidden downloads: CIFAR-10 and MNIST require an explicit root.
- No silent fallback from a differentiable plan to a stop-grad plan (or the reverse).
- No refactor of the existing studies in the first pass; migration is incremental and parity-gated.

---

## 2. Layering

```
contracts.py          protocols and small dataclasses; no algorithms
time_sampling.py      shared (r,t) sampler: uniform/logit-normal, sorted, diagonal cap
data/                 DatasetSpec → Dataset; toys, CIFAR-10, MNIST
models/               VelocityMLP, DiT; MeanFlowMLP; no training
couplings/            independent, fixed-random, W2 pool/global, MAC, teacher/reflow
trainers/flow_matching/ CFM, weighted CFM (mac_topk), learned-cost
trainers/drift/       one-step kernel drifting (field, features, trainer)
trainers/mean_flow/   one-step MeanFlow (JVP + optional two-time drift)
metrics/              sliced W2, energy, exact W2, straightness, FID, pixel MMD/FID
logging/              run directory, JSONL, optional TensorBoard
config.py             component configs and ExperimentConfig
experiment.py         composition root: build, run, checkpoint, record
```

**Dependency direction.** `contracts` imports only numpy/torch. Each area imports `contracts` and
its own config. No area imports `trainers`. `trainers` may import `couplings`, `data`, `models`,
`metrics`. Only `experiment` imports everything.

**Study layer.** `experiments/studies/flow_matching*` keeps `configs/`, `run.py`, `analyse.py` and
`README.md` only. A study may not implement a coupling, a MAC cost, a training loop or a sampler.

---

## 3. Contracts

The canonical definitions are in `src/flow_matching/contracts.py`. The important ones:

```python
DatasetSpec(kind, dim, n_train, n_eval, seed, noise, modes, root)
Dataset.sample(n, *, split, rng) -> Float[np.ndarray, "n d"]

VelocityModel.__call__(x: Float[torch.Tensor, "b d"], t: Float[torch.Tensor, " b"])
    -> Float[torch.Tensor, "b d"]

Generator.__call__(epsilon: Float[torch.Tensor, "b d"]) -> Float[torch.Tensor, "b d"]
MeanFlowModel.__call__(z: Float[torch.Tensor, "b d"], r: Float[torch.Tensor, " b"],
                       t: Float[torch.Tensor, " b"]) -> Float[torch.Tensor, "b d"]
FeatureExtractor.__call__(x) -> Sequence[Float[torch.Tensor, "b features"]]

PairBatch(x0, x1, weights=None, info={})
CouplingContext(x0_pool, x1_pool, model, step, rng, device)
Coupling.pairs(context, *, batch_size) -> PairBatch

Metric.__call__(generated, reference) -> float

Trainer.fit(dataset, coupling=None, *, steps, seed, batch_size, device, hooks) -> TrainResult
Trainer.sample(n, *, steps=1, seed=0, sampler="one_step") -> Float[np.ndarray, "n d"]
FlowMatchingTrainer: semantic marker for coupling-based, Euler/RK4 trainers
Trainer.sample(n, *, steps, seed, sampler) -> Float[np.ndarray, "n d"]
```

`steps` is integration steps. The user-facing budget is NFE: `nfe_to_steps(10, "rk4") == 3`
(12 evaluations), so `TrainerConfig.nfe` is never passed directly to an RK4 sampler.

Rules:

- **No `Any`.** Component configs are frozen dataclasses; diagnostics use
  `Mapping[str, float]`.
- **No model ownership in couplings.** A coupling receives a model in the context and may call it
  under `torch.no_grad()`; it may not create an optimiser.
- **Stop-grad is a coupling property.** MAC couplings return detached plans. The learned-cost
  coupling returns a differentiable plan. Each has an explicit test.
- **Sampling is shared.** `sample_columns(plan, rng)` and `sample_pairs(plan, rng, batch_size)` live
  in `couplings/sampling.py`; no study reimplements `multinomial`.
- **Pools are tensors.** The trainer converts the dataset's NumPy pools once; couplings do not
  convert on every step.

---

## 4. Component specifications

### 4.1 `data/`

- `ToyDataset(spec)` supports `two_moons`, `eight_gaussians`, `checkerboard4`,
  `gaussian_mixture` and `swiss_roll`; deterministic per `(spec.seed, split)`.
- `swiss_roll` is a standard 2-D roll scaled by 0.2 and projected into `spec.dim >= 2` by a fixed
  seeded column-orthonormal matrix (`dim=2` is the identity). The projection preserves pairwise
  distances, so the intrinsic geometry is unchanged.
- `CIFAR10Dataset(spec)` reads an existing root; no implicit download. It exposes the same
  `sample` API and returns `Float[np.ndarray, "n d"]` in `[0, 1]`.
- `MNISTDataset(spec)` reads an existing torchvision-style root; no implicit download. It
  returns flattened `(n, 784)` float32 rows in `[-1, 1]` and checks the raw IDX files at
  construction.
- `build_dataset(spec)` is a registry; unknown kinds raise `ValueError` naming the known kinds.
- Tests: determinism, shapes, ranges, mode counts, CIFAR/MNIST root errors, tiny IDX load.

### 4.2 `models/`

- `VelocityMLP(dim, config)` — configurable width/depth/activation/time features.
- `DiT(config)` — patch size, width, depth, image size; used by CIFAR.
- `MeanFlowMLP(dim, config, prediction="x"|"u")` — two-time model for MeanFlow; input
  `[z, Fourier(r), Fourier(t), t-r]`; satisfies `MeanFlowModel`, not `VelocityModel`.
- `flow_map(model, z, r, t)` — the two-time map `F = (r/t)z + (1-r/t)x` for x-prediction and
  `F = z - (t-r)u` for u-prediction; `F(z,t,t)=z`, `F(epsilon,0,1)=x`.
- `build_mean_flow_model(config, dim, prediction)` — MLP only in this slice; the pixel DiT is a
  future implementation of the same protocol.
- Tests: output shape, time conditioning changes the output, parameter count sanity, CPU/GPU
  device move (GPU test skipped if unavailable), MeanFlow interval `0 <= r <= t`.

### 4.3 `couplings/`

- `IndependentCoupling`: fresh noise and a fresh random partner each step.
- `FixedRandomCoupling`: fixed noise pool and a fixed permutation; the control for `global_ot`.
- `OTPoolCoupling(pool, solver)`: exact POT on a fresh or fixed pool; `solver` is `"emd"` or
  `"sinkhorn"`; stop-grad; returns selected pairs.
- `GlobalOTCoupling`: one exact plan between the fixed noise set and the full training set,
  computed once and cached; stop-grad.
- `MACCoupling(reg, plan, warmup, pool)`: endpoint MAC cost at `t=0,1`, factorized; stop-grad;
  plan sampled once per row. `reg` is dimensionless (`eps = reg * std(centred cost)`), matching
  the CIFAR study and `_sinkhorn_grad`; the old toy `common.sinkhorn_pairs` used an absolute POT
  `reg`, so a migrated toy must state which convention it uses.
- `MACTopKCoupling(top_fraction, lam)`: independent base pairs, per-pair MAC error, lowest
  `top_fraction` weight `1 + lam`; consumed by `WeightedCFMTrainer`. No OT solve.
- `TeacherRoutedCoupling`: teacher bank + exact plan; `ReflowCoupling`: teacher pairs without OT.
- `LearnedCostCoupling`: a differentiable plan for the learned-cost trainer; it must not detach.
- `mac_cost_direct(model, x0, x1)` and `mac_cost_fast(model, x0, x1)` are module-level, float64
  for the parity test. `fast` is two Gram matrices; `direct` is the literal
  `v(x0,0) + x0` / `v(x1,1) - x1` form.
- `sample_columns(plan, rng)` returns one column per row; `sample_pairs` is the only sampler used
  by trainers.
- Tests: direct vs fast `< 1e-10` on float64; t=1 sign; stop-grad for MAC; grad for learned;
  same seed → same pairs; plan row/column validity.

### 4.4 `trainers/`

- `trainers/flow_matching/CFMTrainer`: model, Adam, CFM loss `||v(x_t,t) - (x1 - x0)||²`, two
  EMAs (a faster coupling EMA and a slower evaluation EMA), Euler/RK4 sampling,
  checkpoint/resume. Its config is `CFMTrainerConfig` (child of `FlowMatchingTrainerConfig`,
  which is a child of `TrainerConfig`). `CFMTrainer` is the concrete conditional-FM trainer, not
  the general trainer and not a rename of all flow-matching variants.
- `trainers/drift/DriftTrainer`: one-step generator, generated batch as negatives, `n_pos` real
  positives, kernel drifting field in feature space, `MSE(x, sg(x+V))`, one forward pass at
  sampling. Sampling reads the evaluation EMA, not the raw model that produced the negatives.
  `DriftTrainerConfig` has `n_pos`, `feature_kind` and a frozen `field_config`; the trainer builds
  the field from it or accepts an injected `DriftField`. It does not consume a coupling.
- `LaplacianDriftField(temperature, normalization)` is the Laplacian kernel field.
  `normalization="joint"` is Algorithm 2 (joint softmax, row/column normalization);
  `"separate"` is the population mean-shift with one softmax per side. A
  `LaplacianDriftConfig` with several temperatures becomes a `SumDriftField`.
- `GaussianDriftField(sigma, noised)` uses the Gaussian kernel, separate positive/negative
  softmaxes, same-batch negatives and diagonal removal. `noised=False` evaluates the clean score
  at `x`; `noised=True` evaluates it at `z = x + sigma * epsilon`. Both return `sigma^2` times
  the score difference (the mean-shift scale), not the exact KL velocity.
- `trainers/mean_flow/MeanFlowTrainer`: two-time `MeanFlowModel`, independent data/noise pairs,
  `u = (z-x)/t`, `V = u + (t-r) * d u/dt` with a stopped-gradient JVP along `(v, 0, 1)`, and
  `MSE(V, epsilon-x)`. Sampling is one forward pass at `(r=0, t=1)`. `MeanFlowTrainerConfig`
  selects `prediction="x"|"u"` and a `TimeSamplerConfig`; the shared `time_sampling.py`
  implements the paper sampler (independent uniform/logit-normal draws, sort, diagonal cap)
  and the explicit legacy conditional-uniform pairing. The trainer rejects a coupling because
  `CouplingContext.model` is a `VelocityModel`, not a two-time MeanFlow model.
  `MeanFlowDriftConfig` optionally adds a separate grouped drift batch: one `(r,t)` per group,
  independent positives noised to `r`, features scaled by the median pairwise positive distance
  (or a fixed `feature_scale`) for the kernel, and `MSE(y, sg(y+V))` in raw feature units by
  default (`loss_weighting="raw"`, averaged uniformly over valid groups; equals `DriftTrainer`
  at `corner`). `loss_weighting="normalized"` is an explicit reference option weighting raw
  errors by `1/s(r)^2`; `pair_mode="IntermediateMultiDrift"` is the full region,
  `"IntermediateDrift"` and `"corner"` are controls.
  The pMF batch keeps its per-sample sampler. The main code is `trainers/mean_flow/drift.py`.
- `WeightedCFMTrainer`: same loop with `PairBatch.weights` (mac_topk); validates weights.
- `LearnedCostTrainer`: two optimisers (velocity + cost), differentiable plan from
  `couplings.learned.sinkhorn_plan_torch`; the cost network is injected at construction
  (`build_trainer(..., cost_model=...)`), because it is training state, not a coupling context
  field. All knobs live in `LearnedCostTrainerConfig`; the constructor takes only the model,
  the cost model, that config and `device`. `require_trainable` in `trainers/base.py` is the
  single parameter check for both models.
- A trainer logs `TrainStats` through `hooks`; it does not write files.
- `FlowMatchingTrainer` is a semantic marker protocol; `DriftTrainer` implements the general
  `Trainer` but not the FM marker.
- Tests: one step lowers a trivial loss, checkpoint round-trip, sampler shapes, weights applied,
  learned-cost requires grad.

### 4.5 `metrics/`

- `SlicedW2(projections, seed)`, `EnergyDistance`, `ExactW2` (POT), `Straightness`, `FID`,
  `RBFMMD` (biased identity-pixel RBF MMD), `PixelFID` (identity-pixel Gaussian Fréchet).
- Metrics receive arrays; `Straightness` is a model diagnostic and may take `(model, sampler)`
  explicitly — document the deviation.
- Tests: identical samples → 0, shifted samples → positive, seed determinism, FID unavailable
  raises a clear error, pixel MMD/FID identity and mismatch checks.

### 4.6 `logging/` and `experiment.py`

Run directory:

```
experiments/out/flow_matching/<experiment>/<arm>/<seed>/
├── config.json          resolved ExperimentSpec
├── git.json             commit + dirty flag
├── metrics.jsonl        append-only TrainStats
├── checkpoints/         model/optimiser/EMA
├── samples/             optional image/grid samples
└── record.json          final RunRecord-compatible metrics
```

- `RunLogger` writes JSONL and optionally TensorBoard scalars.
- `experiment.py` resolves the config, builds components, runs seeds × arms, writes the record,
  and never computes a metric itself.
- `--dry-run` validates and prints the resolved plan without training.
- `--resume` skips completed `(arm, seed)` with a valid `record.json`.
- Tests: dry-run composes every registered component, resume skips, config snapshot is complete.

---

## 5. Configuration and arms

`config.py` is both the runtime schema and the Hydra schema. `hydra_config.py` only registers
those dataclasses with `ConfigStore`, composes YAML, and converts to `ExperimentSpec`; there is no
second set of Hydra-only config classes. The resolved config is always written to `config.json`.

```python
@dataclass(frozen=True)
class Arm:
    name: str
    dataset: DatasetSpec
    model: ModelConfig
    coupling: CouplingConfig
    trainer: TrainerConfig
    metrics: tuple[MetricConfig, ...]
    overrides: Mapping[str, object] = field(default_factory=dict)

@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    arms: tuple[Arm, ...]
    seeds: tuple[int, ...]
    steps: int
    out_root: Path
```

The experiment is the only place that sets `lambda`, `reg`, pool size, steps, NFE and seeds:

```yaml
experiment: mac_lambda
seeds: [0, 1, 2]
steps: 10000
arms:
  - name: mac_l0.1
    dataset: {kind: eight_gaussians}
    model: {kind: mlp, hidden: 128, depth: 2}
    coupling: {kind: mac, reg: 0.5, plan: sinkhorn, lambda: 0.1}
    trainer: {kind: cfm, lr: 0.001}
    metrics: [{kind: sliced_w2, projections: 512}]
  - name: mac_l0.3
    coupling: {kind: mac, reg: 0.5, plan: sinkhorn, lambda: 0.3}
```

Changing an arm is a config edit, never a new Python class. Hydra is the front door
(`python -m flow_matching.run` or `python -m flow_matching`); `hydra.job.chdir=false` and
`experiments/out` stays explicit.

---

## 6. Testing and parity gates

Unit tests live in `tests/flow_matching_*_test.py` (the `.gitignore` ignores `test_*.py`). Minimum:

1. `tests/flow_matching_mac_test.py` — direct vs fast, t=1 sign, stop-grad.
2. `tests/flow_matching_couplings_test.py` — same-seed determinism, plan validity, sampler
   one-column-per-row.
3. `tests/flow_matching_data_test.py` — shapes, ranges, determinism, CIFAR root.
4. `tests/flow_matching_models_test.py` — shapes, time conditioning, parameter count.
5. `tests/flow_matching_trainers_test.py` — one-step loss, checkpoint, weights, learned grad.
6. `tests/flow_matching_metrics_test.py` — zero for identical, positive for shifted, determinism.
7. `tests/flow_matching_experiment_test.py` — dry-run, config snapshot, resume.
8. `tests/flow_matching_parity_test.py` — migrated toy and CIFAR smoke paths reproduce the old
   metrics on a fixed seed (skipped until migration).

**Parity rule.** A migrated path is accepted only if, on the same seed and steps:
- `max |mac_direct - mac_fast| < 1e-10` (float64);
- MAC plan has no gradient; learned plan has a gradient;
- the new trainer's metrics equal the old path's metrics to the stated tolerance (or the
  difference is explained in the migration record).

---

## 7. Migration plan

1. **Freeze.** Do not tune or re-run the invalid 2-D MAC / learned-cost results while refactoring.
2. **Primitives.** Implement contracts, `mac_cost_direct/fast`, `sample_columns`, and their tests.
3. **Components.** Implement data, models, couplings, trainers, metrics behind the contracts.
4. **Experiment skeleton.** Dry-run composes every component; one toy arm trains end-to-end.
5. **Migrate toys.** Compare `common.mac_error` + `toys.train_mac` on a fixed seed.
6. **Migrate CIFAR.** Compare `cifar._mac_cost` + `_couple` on a 100-step smoke run.
7. **Migrate learned cost.** Compare `cifar_learned._sinkhorn_grad`; assert differentiability.
8. **Retire copies.** Only after parity: move the old per-study implementations to `legacy/`
   (never delete results).

**Invalid results.** The `/srv` 2-D MAC run at `a48feed` and the pre-`6f1a788` CIFAR learned run
remain invalid; do not use them as parity references.

---

## 8. Packaging and repository rules

- The package is `src/flow_matching/`; `pyproject.toml` needs one additive include:
  `"flow_matching*"`. This is a deliberate exception to the inverse-OT packaging restriction and
  must be called out in the commit.
- Hydra and TensorBoard are an optional extra, not core dependencies:
  `pip install -e ".[flow-matching]"` installs `hydra-core` (config front door) and `tensorboard`
  (live view). Component modules never import either package; only `hydra_config.py` and the
  optional writer in `logging/store.py` do.
- No changes under `src/hello_ot/**`, `src/iot/**`, `docs/**`, `examples/**`, `scripts/**`,
  `setup.py`, `MANIFEST.in`.
- Tests are `tests/flow_matching_*_test.py`; do not use `test_*.py` (ignored).
- Bilingual docstrings, EN first; `jaxtyping` on public array arguments; no bare `Array`.
- `ruff check --select F401,F811,F841,E9 src/flow_matching` must stay clean.
- Studies keep the existing `run.py` + `analyse.py` + records convention.

---

## 9. Ownership for the first implementation pass

| owner | writes | must not write |
| --- | --- | --- |
| data | `src/flow_matching/data/**`, `tests/flow_matching_data_test.py` | other areas, contracts |
| models | `src/flow_matching/models/**`, `tests/flow_matching_models_test.py` | other areas, contracts |
| couplings | `src/flow_matching/couplings/**`, `tests/flow_matching_couplings_test.py`, `tests/flow_matching_mac_test.py` | other areas, contracts |
| trainers | `src/flow_matching/trainers/**`, `tests/flow_matching_trainers_test.py` | other areas, contracts |
| metrics | `src/flow_matching/metrics/**`, `tests/flow_matching_metrics_test.py` | other areas, contracts |
| tests | `tests/flow_matching_experiment_test.py`, `tests/flow_matching_parity_test.py` | library source |
| parent | `contracts.py`, `config.py`, `experiment.py`, `logging/**`, packaging, integration | — |

Contract changes require the parent, not an area agent. If an implementation needs a different
signature, report it; do not edit `contracts.py`.

---

## 10. Open decisions

1. **Hydra.** Adopted. `config.py` is the only schema; `hydra_config.py` is the thin adapter.
2. **Live view.** TensorBoard first; W&B offline only if requested.
3. **CIFAR dependency.** `torchvision` is present in the environment; keep it a lazy import so toy
   tests never need the dataset.
4. **Old studies.** They stay untouched until the parity tests pass; migration is a separate
   commit per study.
