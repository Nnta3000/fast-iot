"""
EN: **One-step drifting toy: Gaussian noise -> two-Gaussian target.**

    This is the first study of one-step methods. It trains the `DriftTrainer` from
    `src/flow_matching/trainers/drift` on a 2-D two-Gaussian target, saves one-step samples at
    selected training steps, and records distribution distances. The target is the library's
    `gaussian_mixture` with `modes=2` (centres at (-2, 0) and (2, 0), base sigma 0.1 plus additive
    jitter 0.4, effective sigma 0.41); the source is N(0, I), obtained by a residual generator
    whose output layer is zero at initialization. The generator is a small MLP, sampled in one
    forward pass.

    This is a toy, not a CIFAR or ImageNet experiment, and not an inverse-OT experiment.

CN: **一步式 drifting toy：高斯噪声 -> 双高斯目标。** 一步式方法的第一个研究。使用
    `src/flow_matching/trainers/drift` 的 `DriftTrainer`，在 2-D 双高斯目标上训练，保存若干训练步的一步样本，
    并记录分布距离。目标为库内 `gaussian_mixture` 的 `modes=2`（中心 (-2,0)、(2,0)，基础 sigma 0.1
    加 0.4 的额外抖动，等效 sigma 0.41）；源分布为 N(0,I)，由输出层零初始化的残差生成器给出。
    生成器为小型 MLP，采样只需一次前向。
    这是 toy，不是 CIFAR/ImageNet，也不是 inverse-OT 实验。

    python -m experiments.studies.one_step.drifting_two_gaussians.run --tag v1
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from experiments.records import RunLog, RunRecord, write_records
from flow_matching.config import (
    DatasetSpec,
    DriftTrainerConfig,
    FieldConfig,
    GaussianDriftConfig,
    LaplacianDriftConfig,
    ModelConfig,
)
from flow_matching.contracts import TrainStats
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import GeneratorMLP, build_generator
from flow_matching.trainers.drift import DriftTrainer

OUT: Path = Path("experiments/out/one_step/drifting_two_gaussians")
TARGET_KIND: str = "gaussian_mixture"
TARGET_MODES: int = 2
TARGET_DIM: int = 2
TARGET_CENTRE: float = 2.0
TARGET_SIGMA: float = 0.1
TARGET_NOISE: float = 0.4
TARGET_EFFECTIVE_SIGMA: float = math.hypot(TARGET_SIGMA, TARGET_NOISE)
TRAIN_POINTS: int = 8192
TARGET_SAMPLES: int = 4096
SNAPSHOT_SAMPLES: int = 600
BATCH: int = 256
N_POS: int = 256
HIDDEN: int = 128
DEPTH: int = 3
LR: float = 1e-3
TEMPERATURE: float = 0.1
DEFAULT_STEPS: int = 10_000
LOG_EVERY: int = 100
SNAPSHOT_STEPS: tuple[int, ...] = (0, 100, 500, 1000, 2500, 10_000)
PROJECTIONS: int = 512


class _ResidualGenerator(nn.Module):
    """A generator `x = epsilon + inner(epsilon)` with a zeroed output layer at init.

    EN: At initialization the inner MLP returns zero, so the generated distribution is exactly
    the Gaussian noise source. This is the paper's "Gaussian -> two Gaussians" starting point,
    not an identity model: all inner weights except the output layer keep their usual random
    initialization.
    CN: 初始化时内部 MLP 输出零，因此生成分布恰好是高斯噪声源；这就是论文 “Gaussian -> two
    Gaussians” 的起点，而不是恒等模型：除输出层外，内部权重保持通常的随机初始化。
    """

    def __init__(self, inner: nn.Module, *, dim: int) -> None:
        super().__init__()
        self.inner = inner
        self.dim = int(dim)

    def forward(self, epsilon: Tensor) -> Tensor:
        """EN: one-step generator. CN: 一步生成器。"""
        return epsilon + self.inner(epsilon)


class _SnapshotHook:
    """Capture one-step samples and their training loss at selected steps.

    EN: The same noise seed is reused at every capture, so a point can be followed across
    snapshots. This is a study-side `TrainHook`; the trainer stays free of plotting concerns.
    CN: 每次快照复用同一个噪声种子，因此可以跨快照追踪同一个点。它属于研究侧 `TrainHook`；
    训练器不负责画图。
    """

    def __init__(
        self,
        trainer: DriftTrainer,
        *,
        steps: Sequence[int],
        n: int,
        seed: int,
    ) -> None:
        self.trainer = trainer
        self.step_set = frozenset(int(step) for step in steps)
        self.n = int(n)
        self.seed = int(seed)
        self.steps: list[int] = []
        self.losses: list[float] = []
        self.samples: list[np.ndarray] = []

    def capture(self, step: int, loss: float = math.nan) -> None:
        """EN: sample and store one snapshot. CN: 采样并保存一个快照。"""
        value = int(step)
        if value in self.steps:
            return
        self.steps.append(value)
        self.losses.append(float(loss))
        self.samples.append(
            np.asarray(self.trainer.sample(self.n, seed=self.seed), dtype=np.float32)
        )

    def __call__(self, stats: TrainStats) -> None:
        """EN: `TrainHook` entry. CN: `TrainHook` 入口。"""
        if int(stats.step) in self.step_set:
            self.capture(int(stats.step), float(stats.loss))


class _LogHook:
    """Forward `TrainStats` to the study's `RunLog`."""

    def __init__(self, log: RunLog) -> None:
        self.log = log

    def __call__(self, stats: TrainStats) -> None:
        drift = float(stats.extra.get("drift_norm", float("nan")))
        self.log.line(
            f"step {stats.step}: loss {stats.loss:.6e} "
            f"drift {drift:.6e} grad {stats.grad_norm:.3e}"
        )


def _build_source_generator(
    *, source_init: str, seed: int
) -> nn.Module:
    """Build the one-step generator and apply the requested initialization.

    EN: `gaussian` zeroes the output layer and adds the residual skip, so `f(epsilon) = epsilon`
    at step 0. `random` keeps the raw MLP output. Both use the same architecture and number of
    parameters.
    CN: `gaussian` 将输出层置零并加上残差跳连，因此第 0 步 `f(epsilon) = epsilon`；`random` 保留原始
    MLP 输出。两者架构与参数量相同。
    """
    torch.manual_seed(int(seed))
    config = ModelConfig(kind="mlp", hidden=HIDDEN, depth=DEPTH, time_features=0)
    generator = build_generator(config, dim=TARGET_DIM)
    if source_init == "random":
        return generator
    if source_init != "gaussian":
        raise ValueError(f"unknown source_init {source_init!r}; known: gaussian, random")
    if not isinstance(generator, GeneratorMLP):
        raise TypeError("the Gaussian source initialization needs the MLP generator")
    output = generator.inner.net[-1]
    if not isinstance(output, nn.Linear):
        raise TypeError("the MLP generator's last layer must be nn.Linear")
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return _ResidualGenerator(generator, dim=TARGET_DIM)


def _mode_metrics(
    samples: np.ndarray,
    *,
    centre: float,
) -> dict[str, float]:
    """Mode weight, centre and within-mode width, split by the sign of the first coordinate.

    EN: The target modes are at `-centre` and `+centre` on the first axis. The split is by sign,
    not by a learned assignment; with well-separated modes it is unambiguous.
    CN: 目标模态在第一个坐标轴上的 `-centre` 与 `+centre`。按符号划分，而不是学习分配；模态分离良好时
    划分没有歧义。
    """
    left = samples[samples[:, 0] < 0.0]
    right = samples[samples[:, 0] >= 0.0]
    if left.size == 0 or right.size == 0:
        return {
            "mode_weight_error": float("nan"),
            "mode_centre_error": float("nan"),
            "within_mode_std": float("nan"),
        }
    weight_left = float(left.shape[0] / samples.shape[0])
    centre_error = 0.5 * (
        abs(float(left[:, 0].mean()) + centre) + abs(float(right[:, 0].mean()) - centre)
    )
    within_std = 0.5 * (
        float(left.std(axis=0).mean()) + float(right.std(axis=0).mean())
    )
    return {
        "mode_weight_error": abs(weight_left - 0.5),
        "mode_centre_error": centre_error,
        "within_mode_std": within_std,
    }


def _capture_steps(steps: int) -> tuple[int, ...]:
    """The sorted capture schedule for a run of `steps` steps."""
    selected = [step for step in SNAPSHOT_STEPS if step <= steps]
    if steps not in selected:
        selected.append(steps)
    return tuple(sorted(set(selected)))


def _field_config(name: str, temperature: float) -> FieldConfig:
    """Map the study's field name to a frozen field config."""
    if name == "laplacian":
        return LaplacianDriftConfig(
            temperatures=(float(temperature),), normalization="joint"
        )
    if name == "gaussian":
        return GaussianDriftConfig(sigma=float(temperature), noised=False)
    if name == "gaussian_noised":
        return GaussianDriftConfig(sigma=float(temperature), noised=True)
    raise ValueError(f"unknown field {name!r}")


def _run_seed(
    seed: int,
    *,
    steps: int,
    source_init: str,
    field_name: str,
    field_config: FieldConfig,
    device: str,
    out_dir: Path,
    log: RunLog,
) -> RunRecord:
    """Train one seed, evaluate it, and write its snapshot file."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dataset = build_dataset(
        DatasetSpec(
            kind=TARGET_KIND,
            dim=TARGET_DIM,
            modes=TARGET_MODES,
            n_train=TRAIN_POINTS,
            n_eval=TARGET_SAMPLES,
            noise=TARGET_NOISE,
            seed=int(seed),
        )
    )
    target = dataset.sample(
        TARGET_SAMPLES, split="eval", rng=np.random.default_rng(int(seed) + 1000)
    )
    generator = _build_source_generator(source_init=source_init, seed=int(seed))
    config = DriftTrainerConfig(
        lr=LR,
        batch_size=BATCH,
        n_pos=N_POS,
        field_config=field_config,
        log_every=LOG_EVERY,
        ema_decay=0.999,
    )
    trainer = DriftTrainer(generator, config, device=device)

    eval_seed = int(seed) + 7
    initial = np.asarray(trainer.sample(TARGET_SAMPLES, seed=eval_seed), dtype=np.float64)
    snapshots = _SnapshotHook(
        trainer, steps=_capture_steps(steps), n=SNAPSHOT_SAMPLES, seed=int(seed) + 1
    )
    snapshots.capture(0)
    started = time.perf_counter()
    result = trainer.fit(
        dataset,
        None,
        steps=steps,
        seed=int(seed),
        batch_size=BATCH,
        device=device,
        hooks=(_LogHook(log), snapshots),
    )
    seconds = time.perf_counter() - started
    final = np.asarray(trainer.sample(TARGET_SAMPLES, seed=eval_seed), dtype=np.float64)
    if steps in snapshots.steps:
        snapshots.capture(steps, float(result.final_loss))
    else:  # pragma: no cover - _capture_steps always appends the final step
        raise RuntimeError("the final training step was not captured")

    sliced = SlicedW2(projections=PROJECTIONS, seed=eval_seed)
    energy = EnergyDistance()
    floor_a = dataset.sample(
        TARGET_SAMPLES, split="eval", rng=np.random.default_rng(int(seed) + 2000)
    )
    floor_b = dataset.sample(
        TARGET_SAMPLES, split="eval", rng=np.random.default_rng(int(seed) + 3000)
    )
    metrics = {
        "energy_distance": float(energy(final, target)),
        "energy_floor": float(energy(floor_a, floor_b)),
        "sliced_w2": float(sliced(final, target)),
        "sliced_w2_floor": float(sliced(floor_a, floor_b)),
        "initial_energy_distance": float(energy(initial, target)),
        "initial_sliced_w2": float(sliced(initial, target)),
        "final_loss": float(result.final_loss),
        "drift_norm": float(result.metrics.get("drift_norm", float("nan"))),
        "train_seconds": float(seconds),
        **_mode_metrics(final, centre=TARGET_CENTRE),
    }
    snapshot_path = out_dir / f"snapshots_seed{seed}.npz"
    np.savez(
        snapshot_path,
        steps=np.asarray(snapshots.steps, dtype=np.int64),
        samples=np.stack(snapshots.samples).astype(np.float32),
        losses=np.asarray(snapshots.losses, dtype=np.float64),
        target=np.asarray(target, dtype=np.float32),
        seed=np.asarray(int(seed), dtype=np.int64),
    )
    log.line(
        f"seed {seed} [{field_name}]: energy {metrics['energy_distance']:.4f} "
        f"(floor {metrics['energy_floor']:.4f}), sliced W2 {metrics['sliced_w2']:.4f} "
        f"(floor {metrics['sliced_w2_floor']:.4f}), "
        f"mode weight err {metrics['mode_weight_error']:.4f}, "
        f"within-mode std {metrics['within_mode_std']:.4f}, "
        f"{seconds:.1f}s"
    )
    return RunRecord(
        study="one_step_drifting",
        geometry="gaussian_to_two_gaussians",
        arm="drift",
        k=TARGET_DIM,
        m=BATCH,
        draw=int(seed),
        metrics=metrics,
        config={
            "dataset": asdict(dataset.spec),
            "target": {
                "centre": TARGET_CENTRE,
                "base_sigma": TARGET_SIGMA,
                "noise": TARGET_NOISE,
                "effective_sigma": TARGET_EFFECTIVE_SIGMA,
                "modes": TARGET_MODES,
            },
            "model": asdict(ModelConfig(kind="mlp", hidden=HIDDEN, depth=DEPTH, time_features=0)),
            "trainer": asdict(config),
            "source_init": source_init,
            "steps": int(steps),
            "snapshot_steps": list(snapshots.steps),
            "snapshot_samples": int(SNAPSHOT_SAMPLES),
            "eval_samples": int(TARGET_SAMPLES),
            "projections": int(PROJECTIONS),
            "device": str(trainer.device),
        },
        extra={"snapshots": str(snapshot_path)},
    )


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(
        description="one-step drifting from Gaussian noise to a two-Gaussian toy"
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--source-init", choices=("gaussian", "random"), default="gaussian")
    parser.add_argument(
        "--field",
        choices=("laplacian", "gaussian", "gaussian_noised"),
        default="laplacian",
    )
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    if args.steps < 0:
        raise SystemExit(f"--steps must be >= 0, got {args.steps}")
    if args.temperature <= 0.0:
        raise SystemExit(f"--temperature must be > 0, got {args.temperature}")
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    try:
        log.line(
            f"one-step drifting: target {TARGET_KIND}:{TARGET_MODES}, "
            f"source_init={args.source_init}, field={args.field}, "
            f"temperature={args.temperature:g}, steps={args.steps}, seeds={args.seeds}"
        )
        records = [
            _run_seed(
                int(seed),
                steps=int(args.steps),
                source_init=args.source_init,
                field_name=args.field,
                field_config=_field_config(args.field, float(args.temperature)),
                device=args.device,
                out_dir=out_dir,
                log=log,
            )
            for seed in args.seeds
        ]
        write_records(
            out_dir / "records.json",
            records,
            provenance={
                "question": (
                    "does a one-step drifting generator move Gaussian noise to a "
                    "two-Gaussian target, and what does the evolution look like?"
                ),
                "method": (
                    "DriftTrainer, kernel field in identity feature space, one forward pass; "
                    f"field={args.field}, scale={args.temperature:g}; "
                    "a residual MLP whose output layer is zero at initialization gives the "
                    "Gaussian source"
                ),
                "evaluation": (
                    "energy distance and sliced 2-Wasserstein against a fresh target sample, "
                    "each with a target-to-target floor; mode weight, centre and width"
                ),
                "caveat": "2-D toy; not CIFAR/ImageNet and not inverse OT",
                "seeds": [int(seed) for seed in args.seeds],
            },
        )
        log.line(f"saved {out_dir / 'records.json'}")
        print(f"wrote {out_dir / 'records.json'} and {len(records)} snapshot files")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
