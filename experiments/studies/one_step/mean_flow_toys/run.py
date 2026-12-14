"""
EN: **MeanFlow basic check on the native 2-D toys.**

    This is a first, deliberately small check of `MeanFlowTrainer`: one seed, 5 000 steps,
    x-prediction, and the library's native two-moons / eight-Gaussians / checkerboard targets.
    It is **not** a reproduction of the paper's projected Swiss-roll toy and not a comparison
    study. The driver saves the one-step samples and a target-vs-generated panel so the result
    can be inspected directly.

CN: **MeanFlow 在原生 2-D toy 上的基础检查。** 单种子、5 000 步、x-prediction，使用库内的
    two-moons / eight-Gaussians / checkerboard 目标。它不是论文中投影 Swiss-roll toy 的复现，
    也不是方法对比研究。驱动保存一步采样结果与目标/生成对照图，便于直接查看。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_toys.run
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from experiments.records import RunLog, RunRecord, write_records
from flow_matching.config import (
    DatasetSpec,
    MeanFlowTrainerConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import Dataset, TrainStats
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_mean_flow_model
from flow_matching.trainers import MeanFlowTrainer

OUT: Path = Path("experiments/out/one_step/mean_flow_toys")
TARGETS: tuple[str, ...] = ("two_moons", "eight_gaussians", "checkerboard4")
STEPS: int = 5_000
SEED: int = 0
BATCH: int = 256
HIDDEN: int = 128
DEPTH: int = 3
TIME_FEATURES: int = 4
LR: float = 1e-4
SNAPSHOT_STEPS: tuple[int, ...] = (0, 1000, 2500, 5000)
SNAPSHOT_SAMPLES: int = 1000
EVAL_SAMPLES: int = 4096


class _SnapshotHook:
    """Capture one-step samples at selected training steps.

    EN: The same noise seed is reused at every capture, so the snapshots are comparable. This
    is a study-side hook; `MeanFlowTrainer` has no plotting or file concerns.
    CN: 每次快照复用同一个噪声种子，便于比较。它属于研究侧；`MeanFlowTrainer` 不负责画图或写文件。
    """

    def __init__(
        self,
        trainer: MeanFlowTrainer,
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

    def capture(self, step: int, loss: float = float("nan")) -> None:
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
    """Forward selected `TrainStats` to the study log."""

    def __init__(self, log: RunLog) -> None:
        self.log = log

    def __call__(self, stats: TrainStats) -> None:
        self.log.line(
            f"step {stats.step}: loss {stats.loss:.6e} "
            f"grad {stats.grad_norm:.3e} t {stats.extra.get('t_mean', float('nan')):.3f} "
            f"r {stats.extra.get('r_mean', float('nan')):.3f}"
        )


def _sample_target(dataset: Dataset, seed: int) -> np.ndarray:
    """EN: fresh evaluation target sample. CN: 新的评估目标样本。"""
    return dataset.sample(
        EVAL_SAMPLES,
        split="eval",
        rng=np.random.default_rng(int(seed) + 1000),
    )


def _run_target(
    target: str,
    *,
    out_dir: Path,
    log: RunLog,
) -> RunRecord:
    """Train one target, save samples and return its record."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dataset = build_dataset(
        DatasetSpec(
            kind=target,
            dim=2,
            n_train=4096,
            n_eval=EVAL_SAMPLES,
            seed=SEED,
        )
    )
    target_sample = _sample_target(dataset, SEED)
    model_config = ModelConfig(
        kind="mlp",
        hidden=HIDDEN,
        depth=DEPTH,
        time_features=TIME_FEATURES,
    )
    model = build_mean_flow_model(model_config, dim=2, prediction="x")
    config = MeanFlowTrainerConfig(
        batch_size=BATCH,
        lr=LR,
        log_every=500,
        sampler=TimeSamplerConfig(
            kind="logit_normal",
            logit_mean=0.8,
            logit_std=0.8,
            pairing="conditional_uniform",
            off_diagonal_prob=0.5,
            min_time=0.05,
        ),
        prediction="x",
    )
    trainer = MeanFlowTrainer(model, config, device="cpu")
    snapshot_steps = tuple(step for step in SNAPSHOT_STEPS if step <= STEPS)
    if STEPS not in snapshot_steps:
        snapshot_steps = (*snapshot_steps, STEPS)
    snapshots = _SnapshotHook(
        trainer,
        steps=snapshot_steps,
        n=SNAPSHOT_SAMPLES,
        seed=SEED + 1,
    )
    snapshots.capture(0)
    started = time.perf_counter()
    result = trainer.fit(
        dataset,
        None,
        steps=STEPS,
        seed=SEED,
        batch_size=BATCH,
        device="cpu",
        hooks=(_LogHook(log), snapshots),
    )
    seconds = time.perf_counter() - started
    generated = np.asarray(trainer.sample(EVAL_SAMPLES, seed=SEED + 7), dtype=np.float64)

    floor_a = dataset.sample(
        EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 2000)
    )
    floor_b = dataset.sample(
        EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 3000)
    )
    energy = EnergyDistance()
    sliced = SlicedW2(projections=256, seed=SEED + 7)
    metrics = {
        "energy_distance": float(energy(generated, target_sample)),
        "energy_floor": float(energy(floor_a, floor_b)),
        "sliced_w2": float(sliced(generated, target_sample)),
        "sliced_w2_floor": float(sliced(floor_a, floor_b)),
        "final_loss": float(result.final_loss),
        "sample_std_x": float(generated[:, 0].std()),
        "sample_std_y": float(generated[:, 1].std()),
        "train_seconds": float(seconds),
    }
    snapshot_path = out_dir / f"snapshots_{target}.npz"
    np.savez(
        snapshot_path,
        steps=np.asarray(snapshots.steps, dtype=np.int64),
        samples=np.stack(snapshots.samples).astype(np.float32),
        losses=np.asarray(snapshots.losses, dtype=np.float64),
        target=np.asarray(target_sample, dtype=np.float32),
        seed=np.asarray(SEED, dtype=np.int64),
    )
    log.line(
        f"{target}: energy {metrics['energy_distance']:.5f} "
        f"(floor {metrics['energy_floor']:.5f}), sliced W2 "
        f"{metrics['sliced_w2']:.5f} (floor {metrics['sliced_w2_floor']:.5f}), "
        f"loss {metrics['final_loss']:.4f}, {seconds:.1f}s"
    )
    return RunRecord(
        study="one_step_mean_flow",
        geometry=target,
        arm="mean_flow_x",
        k=2,
        m=BATCH,
        draw=SEED,
        metrics=metrics,
        config={
            "dataset": asdict(dataset.spec),
            "model": asdict(model_config),
            "trainer": asdict(config),
            "steps": STEPS,
            "snapshot_steps": list(snapshots.steps),
            "snapshot_samples": SNAPSHOT_SAMPLES,
            "eval_samples": EVAL_SAMPLES,
            "seed": SEED,
        },
        extra={"snapshots": str(snapshot_path)},
    )


def main() -> int:
    """EN: entry point. CN: 入口。"""
    out_dir = OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    try:
        log.line(
            f"MeanFlow basic check: targets={TARGETS}, steps={STEPS}, "
            f"batch={BATCH}, hidden={HIDDEN}, depth={DEPTH}, lr={LR}"
        )
        records = [_run_target(target, out_dir=out_dir, log=log) for target in TARGETS]
        write_records(
            out_dir / "records.json",
            records,
            provenance={
                "question": (
                    "does the current MeanFlowTrainer produce a usable one-step distribution "
                    "on the native 2-D toys?"
                ),
                "method": (
                    "MeanFlowMLP, x-prediction, logit-normal (t,r) sampler, one-step sample "
                    "at (r=0,t=1); one seed"
                ),
                "evaluation": (
                    "energy distance and sliced 2-Wasserstein against a fresh target sample, "
                    "each with a target-to-target floor"
                ),
                "caveat": (
                    "one seed and 5k steps; not the paper's projected Swiss-roll toy and not "
                    "an ImageNet experiment"
                ),
            },
        )
        log.line(f"saved {out_dir / 'records.json'}")
        print(f"wrote {out_dir / 'records.json'}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
