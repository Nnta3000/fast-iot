"""
EN: **Full 8-Gaussians grid: drift, intermediate drift, intermediate multi-drift, pMF and
their combinations.**

    One seed, 5 000 steps, 128x3 SiLU MLP, batch 256, Adam 1e-3, one shared drift field and
    drift sampler. The arms differ only in which loss terms are active and in the drift pair
    mode:
    - pure: Drift (canonical), MeanFlowDrift (the same MeanFlowMLP at (0,1)),
      IntermediateDrift, IntermediateMultiDrift;
    - pMF only: pMF;
    - hybrids: pMF+Drift (corner), pMF+IntermediateDrift, pMF+IntermediateMultiDrift.

    Pure arms use `pmf_weight=0` and drift weight 1; hybrids use `pmf_weight=1` and drift
    weight 1. Warmup is 0 and gradient clipping is 0 for all arms.

CN: **8-Gaussians 完整网格：drift、IntermediateDrift、IntermediateMultiDrift、pMF 及其组合。**
    单种子、5 000 步、128x3 SiLU MLP、batch 256、Adam 1e-3，共用漂移场和漂移采样器。各臂只改变
    启用的损失项和漂移配对模式：
    - 纯损失：Drift（规范实现）、MeanFlowDrift（同 MeanFlowMLP 在 (0,1)）、IntermediateDrift、
      IntermediateMultiDrift；
    - 仅 pMF：pMF；
    - 混合：pMF+Drift（corner）、pMF+IntermediateDrift、pMF+IntermediateMultiDrift。
    纯臂 `pmf_weight=0`、漂移权重 1；混合臂 `pmf_weight=1`、漂移权重 1。所有臂 warmup=0、
    梯度裁剪=0。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.eight_gaussians_grid.run
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from experiments.records import RunLog, RunRecord, write_records
from flow_matching.config import (
    DatasetSpec,
    DriftTrainerConfig,
    LaplacianDriftConfig,
    MeanFlowDriftConfig,
    MeanFlowTrainerConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import TrainStats
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_generator, build_mean_flow_model
from flow_matching.trainers import DriftTrainer, MeanFlowTrainer
from flow_matching.trainers.base import module_dtype

OUT: Path = Path("experiments/out/one_step/eight_gaussians_grid")
TARGET: str = "eight_gaussians"
STEPS: int = 5_000
SEED: int = 0
BATCH: int = 256
N_POS: int = 256
HIDDEN: int = 128
DEPTH: int = 3
TIME_FEATURES: int = 4
LR: float = 1e-3
EVAL_SAMPLES: int = 4096
PROJECTIONS: int = 256
DRIFT_BATCH: int = 256
DRIFT_GROUP: int = 128
DRIFT_POSITIVES: int = 128
SNAPSHOT_STEPS: tuple[int, ...] = (0, 1_000, 2_500, 5_000)

DriftMode = Literal["corner", "IntermediateDrift", "IntermediateMultiDrift"]


@dataclass(frozen=True)
class ArmSpec:
    """One grid arm: trainer, pMF weight and optional drift pair mode."""

    name: str
    trainer: Literal["drift", "mean_flow"]
    pmf_weight: float
    drift_mode: DriftMode | None


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("Drift", "drift", 0.0, None),
    ArmSpec("MeanFlowDrift", "mean_flow", 0.0, "corner"),
    ArmSpec("IntermediateDrift", "mean_flow", 0.0, "IntermediateDrift"),
    ArmSpec("IntermediateMultiDrift", "mean_flow", 0.0, "IntermediateMultiDrift"),
    ArmSpec("pMF", "mean_flow", 1.0, None),
    ArmSpec("pMF+Drift", "mean_flow", 1.0, "corner"),
    ArmSpec("pMF+IntermediateDrift", "mean_flow", 1.0, "IntermediateDrift"),
    ArmSpec("pMF+IntermediateMultiDrift", "mean_flow", 1.0, "IntermediateMultiDrift"),
)


class _LogHook:
    """Forward training statistics to the study log."""

    def __init__(self, log: RunLog) -> None:
        self.log = log

    def __call__(self, stats: TrainStats) -> None:
        extra = stats.extra
        self.log.line(
            f"step {stats.step}: total {stats.loss:.5e} "
            f"pmf {float(extra.get('pmf_loss', 0.0)):.5e} "
            f"drift {float(extra.get('drift_loss', stats.loss)):.5e} "
            f"grad {stats.grad_norm:.3e}"
        )


class _SnapshotHook:
    """Capture one-step EMA samples at selected training steps."""

    def __init__(
        self,
        trainer: DriftTrainer | MeanFlowTrainer,
        *,
        steps: tuple[int, ...],
        n: int,
        seed: int,
    ) -> None:
        self.trainer = trainer
        self.step_set = frozenset(steps)
        self.n = n
        self.seed = seed
        self.steps: list[int] = []
        self.samples: list[np.ndarray] = []

    def capture(self, step: int) -> None:
        """EN: sample and store one snapshot. CN: 采样并保存一个快照。"""
        value = int(step)
        if value in self.steps:
            return
        self.steps.append(value)
        self.samples.append(
            np.asarray(self.trainer.sample(self.n, seed=self.seed), dtype=np.float32)
        )

    def __call__(self, stats: TrainStats) -> None:
        if int(stats.step) in self.step_set:
            self.capture(int(stats.step))


def _model_config() -> ModelConfig:
    """EN: shared MLP body. CN: 共享 MLP 主体。"""
    return ModelConfig(
        kind="mlp",
        hidden=HIDDEN,
        depth=DEPTH,
        activation="silu",
        time_features=TIME_FEATURES,
    )


def _field_config() -> LaplacianDriftConfig:
    """EN: shared drift field. CN: 共享漂移场。"""
    return LaplacianDriftConfig(temperatures=(0.1, 0.5))


def _pMF_sampler() -> TimeSamplerConfig:
    """EN: legacy pMF sampler used by the existing pMF toy check. CN: 旧 pMF 采样器。"""
    return TimeSamplerConfig(
        kind="logit_normal",
        logit_mean=0.8,
        logit_std=0.8,
        pairing="conditional_uniform",
        off_diagonal_prob=0.5,
        min_time=0.05,
    )


def _drift_sampler() -> TimeSamplerConfig:
    """EN: legacy drift sampler used by the pure 8-Gaussians study. CN: 旧漂移采样器。"""
    return TimeSamplerConfig(
        kind="uniform",
        pairing="conditional_uniform",
        off_diagonal_prob=1.0,
        min_time=0.1,
        corner_prob=0.1,
    )


def _sample_raw_meanflow(
    trainer: MeanFlowTrainer, n: int, *, seed: int, dim: int
) -> np.ndarray:
    """EN: raw-weight one-step samples at (0,1). CN: 在 (0,1) 用原始权重一步采样。"""
    model = trainer.model
    was_training = model.training
    model.eval()
    try:
        dtype = module_dtype(model)
        generator = torch.Generator(device=trainer.device).manual_seed(int(seed))
        epsilon = torch.randn(
            (int(n), int(dim)),
            generator=generator,
            device=trainer.device,
            dtype=dtype,
        )
        r = torch.zeros((int(n),), device=trainer.device, dtype=dtype)
        t = torch.ones((int(n),), device=trainer.device, dtype=dtype)
        with torch.no_grad():
            output = model(epsilon, r, t)
            samples = epsilon - output if trainer.config.prediction == "u" else output
        return samples.detach().cpu().numpy()
    finally:
        model.train(was_training)


def _sample_raw_drift(trainer: DriftTrainer, n: int, *, seed: int, dim: int) -> np.ndarray:
    """EN: raw-weight one-step samples from the DriftTrainer generator.
    CN: 从 DriftTrainer 生成器的原始权重一步采样。"""
    model = trainer.model
    was_training = model.training
    model.eval()
    try:
        dtype = module_dtype(model)
        generator = torch.Generator(device=trainer.device).manual_seed(int(seed))
        epsilon = torch.randn(
            (int(n), int(dim)),
            generator=generator,
            device=trainer.device,
            dtype=dtype,
        )
        with torch.no_grad():
            samples = model(epsilon)
        return samples.detach().cpu().numpy()
    finally:
        model.train(was_training)


def _window(history: list[float]) -> float:
    """EN: mean of the last logged values. CN: 最后若干条日志的均值。"""
    if not history:
        return math.nan
    return float(np.mean(history[-5:]))


def _metrics(
    *,
    result,
    ema: np.ndarray,
    raw: np.ndarray,
    target: np.ndarray,
    floor_a: np.ndarray,
    floor_b: np.ndarray,
    seconds: float,
) -> tuple[dict[str, float], bool]:
    """EN: shared sample and loss metrics; returns (metrics, finite).
    CN: 共享样本与损失指标；返回 (指标, 是否有限)。"""
    finite = bool(np.isfinite(ema).all() and np.isfinite(raw).all())
    history = result.history
    pmf_history = [float(stats.extra.get("pmf_loss", 0.0)) for stats in history]
    drift_history = [
        float(stats.extra.get("drift_loss", stats.loss)) for stats in history
    ]
    if finite:
        energy = EnergyDistance()
        sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
        energy_ema = float(energy(ema, target))
        energy_raw = float(energy(raw, target))
        energy_floor = float(energy(floor_a, floor_b))
        sliced_ema = float(sliced(ema, target))
        sliced_raw = float(sliced(raw, target))
        sliced_floor = float(sliced(floor_a, floor_b))
        std_x = float(ema[:, 0].std())
        std_y = float(ema[:, 1].std())
    else:
        energy_ema = energy_raw = energy_floor = math.nan
        sliced_ema = sliced_raw = sliced_floor = math.nan
        std_x = std_y = math.nan
    metrics = {
        "energy_ema": energy_ema,
        "energy_raw": energy_raw,
        "energy_floor": energy_floor,
        "sliced_w2_ema": sliced_ema,
        "sliced_w2_raw": sliced_raw,
        "sliced_w2_floor": sliced_floor,
        "final_loss": float(result.final_loss),
        "pmf_window": _window(pmf_history),
        "drift_window": _window(drift_history),
        "train_seconds": float(seconds),
        "sample_std_x": std_x,
        "sample_std_y": std_y,
    }
    return metrics, finite


def _run_arm(
    arm: ArmSpec,
    *,
    dataset,
    target: np.ndarray,
    floor_a: np.ndarray,
    floor_b: np.ndarray,
    log: RunLog,
) -> tuple[RunRecord, dict[str, object]]:
    """EN: train and evaluate one arm, returning its record and evolution data.
    CN: 训练并评估一个臂，返回记录与演化数据。"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model_config = _model_config()
    if arm.trainer == "drift":
        model = build_generator(model_config, dim=2)
        config = DriftTrainerConfig(
            kind="drift",
            lr=LR,
            batch_size=BATCH,
            ema_decay=0.999,
            log_every=250,
            n_pos=N_POS,
            feature_kind="identity",
            field_config=_field_config(),
        )
        trainer = DriftTrainer(model, config, device="cpu")
        snapshots = _SnapshotHook(
            trainer, steps=SNAPSHOT_STEPS, n=EVAL_SAMPLES, seed=SEED + 7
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
        ema = np.asarray(trainer.sample(EVAL_SAMPLES, seed=SEED + 7), dtype=np.float64)
        raw = np.asarray(
            _sample_raw_drift(trainer, EVAL_SAMPLES, seed=SEED + 7, dim=2),
            dtype=np.float64,
        )
        trainer_config = config
    else:
        model = build_mean_flow_model(model_config, dim=2, prediction="x")
        drift_config: MeanFlowDriftConfig | None
        if arm.drift_mode is None:
            drift_config = None
        else:
            drift_config = MeanFlowDriftConfig(
                weight=1.0,
                pair_mode=arm.drift_mode,
                batch_size=DRIFT_BATCH,
                group_size=DRIFT_GROUP,
                positives=DRIFT_POSITIVES,
                field_config=_field_config(),
                sampler=_drift_sampler(),
                min_gap=0.05,
                r_zero_prob=0.1,
                warmup_steps=0,
            )
        config = MeanFlowTrainerConfig(
            batch_size=BATCH,
            lr=LR,
            log_every=250,
            sampler=_pMF_sampler(),
            pmf_weight=arm.pmf_weight,
            grad_clip=0.0,
            prediction="x",
            drift=drift_config,
        )
        trainer = MeanFlowTrainer(model, config, device="cpu")
        snapshots = _SnapshotHook(
            trainer, steps=SNAPSHOT_STEPS, n=EVAL_SAMPLES, seed=SEED + 7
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
        ema = np.asarray(trainer.sample(EVAL_SAMPLES, seed=SEED + 7), dtype=np.float64)
        raw = np.asarray(
            _sample_raw_meanflow(trainer, EVAL_SAMPLES, seed=SEED + 7, dim=2),
            dtype=np.float64,
        )
        trainer_config = config
    metrics, finite = _metrics(
        result=result,
        ema=ema,
        raw=raw,
        target=target,
        floor_a=floor_a,
        floor_b=floor_b,
        seconds=seconds,
    )
    snapshot_energy = EnergyDistance()
    snapshot_sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
    snapshot_rows: list[dict[str, float]] = []
    for step, sample in zip(snapshots.steps, snapshots.samples, strict=True):
        if np.isfinite(sample).all():
            snapshot_rows.append(
                {
                    "step": float(step),
                    "energy_ema": float(snapshot_energy(sample.astype(np.float64), target)),
                    "sliced_w2_ema": float(
                        snapshot_sliced(sample.astype(np.float64), target)
                    ),
                }
            )
        else:
            snapshot_rows.append(
                {
                    "step": float(step),
                    "energy_ema": math.nan,
                    "sliced_w2_ema": math.nan,
                }
            )
    loss_history = [
        {
            "step": float(stats.step),
            "loss": float(stats.loss),
            "pmf_loss": float(stats.extra.get("pmf_loss", 0.0)),
            "drift_loss": float(stats.extra.get("drift_loss", stats.loss)),
        }
        for stats in result.history
    ]
    evolution = {
        "loss": loss_history,
        "sample": snapshot_rows,
        "energy_floor": float(snapshot_energy(floor_a, floor_b)),
        "sliced_w2_floor": float(snapshot_sliced(floor_a, floor_b)),
    }
    np.savez(
        OUT / f"snapshots_{arm.name.replace('+', '_')}.npz",
        steps=np.asarray(snapshots.steps, dtype=np.int64),
        samples=np.stack(snapshots.samples).astype(np.float32),
        target=target.astype(np.float32),
    )
    np.savez(
        OUT / f"samples_{arm.name.replace('+', '_')}.npz",
        target=target.astype(np.float32),
        ema=ema.astype(np.float32),
        raw=raw.astype(np.float32),
        seed=np.asarray(SEED, dtype=np.int64),
    )
    log.line(
        f"{arm.name}: energy {metrics['energy_ema']:.5f} "
        f"(floor {metrics['energy_floor']:.5f}), sliced W2 "
        f"{metrics['sliced_w2_ema']:.5f} (floor {metrics['sliced_w2_floor']:.5f}), "
        f"final {metrics['final_loss']:.4e}, finite={finite}, {seconds:.1f}s"
    )
    record = RunRecord(
        study="one_step_eight_gaussians_grid",
        geometry=TARGET,
        arm=arm.name,
        k=2,
        m=BATCH,
        draw=SEED,
        metrics=metrics,
        config={
            "dataset": asdict(dataset.spec),
            "model": asdict(model_config),
            "trainer": asdict(trainer_config),
            "steps": STEPS,
            "eval_samples": EVAL_SAMPLES,
            "seed": SEED,
            "lr": LR,
            "pmf_weight": arm.pmf_weight,
            "drift_mode": arm.drift_mode,
        },
        excluded=not finite,
        status="ok" if finite else "diverged",
    )
    return record, evolution


def main() -> int:
    """EN: entry point. CN: 入口。"""
    OUT.mkdir(parents=True, exist_ok=True)
    log = RunLog(OUT / "run.log")
    try:
        log.line(
            f"8-Gaussians full grid: arms={[arm.name for arm in ARMS]}, steps={STEPS}, "
            f"batch={BATCH}, hidden={HIDDEN}, depth={DEPTH}, lr={LR:g}"
        )
        dataset = build_dataset(
            DatasetSpec(
                kind=TARGET,
                dim=2,
                n_train=4096,
                n_eval=EVAL_SAMPLES,
                seed=SEED,
            )
        )
        target = np.asarray(
            dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 1000)
            ),
            dtype=np.float64,
        )
        floor_a = np.asarray(
            dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 2000)
            ),
            dtype=np.float64,
        )
        floor_b = np.asarray(
            dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 3000)
            ),
            dtype=np.float64,
        )
        records: list[RunRecord] = []
        evolution: dict[str, object] = {}
        for arm in ARMS:
            record, arm_evolution = _run_arm(
                arm,
                dataset=dataset,
                target=target,
                floor_a=floor_a,
                floor_b=floor_b,
                log=log,
            )
            records.append(record)
            evolution[arm.name] = arm_evolution
        (OUT / "evolution.json").write_text(
            json.dumps(
                {
                    "target": TARGET,
                    "snapshot_steps": list(SNAPSHOT_STEPS),
                    "arms": evolution,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        write_records(
            OUT / "records.json",
            records,
            provenance={
                "question": (
                    "compare the pure and pMF-hybrid drift losses on 8-Gaussians with one "
                    "shared parameter set"
                ),
                "method": (
                    "same target/model/batch/steps/lr/field/sampler; pure arms pmf_weight=0, "
                    "hybrids pmf_weight=1; drift weight 1 and warmup 0 everywhere"
                ),
                "evaluation": (
                    "ambient energy distance and sliced W2 with target-to-target floors; "
                    "EMA and raw one-step samples"
                ),
                "caveat": (
                    "one seed and 5k steps; lr=1e-3 (pure drift setting) for every arm"
                ),
            },
        )
        log.line(f"saved {OUT / 'records.json'}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
