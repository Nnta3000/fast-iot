"""
EN: **Pure drift losses on 8-Gaussians.**

    Three loss-only arms (no pMF term):
    - `Drift`: the drifting-paper loss via `DriftTrainer` at (0, 1);
    - `IntermediateDrift`: the two-time drift at r=0 for every t, via `MeanFlowTrainer`
      with `pmf_weight=0`;
    - `IntermediateMultiDrift`: the two-time drift over every r<=t, same trainer and weight.

    One seed, 5 000 steps, 128x3 SiLU MLP, batch 256. The pure drift arms use the
    drifting-paper learning rate `1e-3`.

CN: **8-Gaussians 上的纯漂移损失。** 三个只含漂移损失的臂（无 pMF 项）：
    - `Drift`：通过 `DriftTrainer` 在 (0,1) 的 drifting 论文损失；
    - `IntermediateDrift`：通过 `MeanFlowTrainer(pmf_weight=0)` 在每个 t 上取 r=0 的两时间漂移；
    - `IntermediateMultiDrift`：同一训练器在全部 r<=t 上的两时间漂移。
    单种子、5 000 步、128x3 SiLU MLP、batch 256；纯漂移臂使用 drifting 论文的学习率 `1e-3`。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.pure_drift_8gaussians.run
"""

from __future__ import annotations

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

OUT: Path = Path("experiments/out/one_step/pure_drift_8gaussians")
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

ArmKind = Literal["drift", "IntermediateDrift", "IntermediateMultiDrift"]


@dataclass(frozen=True)
class ArmSpec:
    """One pure-loss arm."""

    name: str
    kind: ArmKind


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("Drift", "drift"),
    ArmSpec("IntermediateDrift", "IntermediateDrift"),
    ArmSpec("IntermediateMultiDrift", "IntermediateMultiDrift"),
)


class _LogHook:
    """Forward training statistics to the study log."""

    def __init__(self, log: RunLog) -> None:
        self.log = log

    def __call__(self, stats: TrainStats) -> None:
        extra = stats.extra
        self.log.line(
            f"step {stats.step}: loss {stats.loss:.5e} "
            f"drift {float(extra.get('drift_loss', stats.loss)):.5e} "
            f"drift_norm {float(extra.get('drift_norm', float('nan'))):.4e} "
            f"grad {stats.grad_norm:.3e}"
        )


def _dataset():
    """EN: the 8-Gaussians target. CN: 8-Gaussians 目标。"""
    return build_dataset(
        DatasetSpec(
            kind=TARGET,
            dim=2,
            n_train=4096,
            n_eval=EVAL_SAMPLES,
            seed=SEED,
        )
    )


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
    """EN: the field used by all three arms. CN: 三个臂共用的场。"""
    return LaplacianDriftConfig(temperatures=(0.1, 0.5))


def _drift_sampler() -> TimeSamplerConfig:
    """EN: drift pair sampler matching the earlier hybrid toy study.
    CN: 与之前 hybrid toy 研究一致的漂移配对采样器。"""
    return TimeSamplerConfig(
        kind="uniform",
        pairing="conditional_uniform",
        off_diagonal_prob=1.0,
        min_time=0.1,
        corner_prob=0.1,
    )


def _sample_raw_meanflow(
    trainer: MeanFlowTrainer,
    n: int,
    *,
    seed: int,
    dim: int,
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


def _metrics(
    trainer: DriftTrainer | MeanFlowTrainer,
    *,
    dataset,
    target: np.ndarray,
    floor_a: np.ndarray,
    floor_b: np.ndarray,
    ema: np.ndarray,
    raw: np.ndarray,
    result,
    seconds: float,
) -> dict[str, float]:
    """EN: shared sample metrics. CN: 共享样本指标。"""
    energy = EnergyDistance()
    sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
    history = result.history
    drift_windows = [
        float(stats.extra.get("drift_loss", stats.loss)) for stats in history
    ]
    return {
        "energy_ema": float(energy(ema, target)),
        "energy_raw": float(energy(raw, target)),
        "energy_floor": float(energy(floor_a, floor_b)),
        "sliced_w2_ema": float(sliced(ema, target)),
        "sliced_w2_raw": float(sliced(raw, target)),
        "sliced_w2_floor": float(sliced(floor_a, floor_b)),
        "final_loss": float(result.final_loss),
        "drift_window": float(np.mean(drift_windows[-5:])) if drift_windows else float("nan"),
        "drift_norm": float(result.metrics.get("drift_norm", float("nan"))),
        "train_seconds": float(seconds),
        "sample_std_x": float(ema[:, 0].std()),
        "sample_std_y": float(ema[:, 1].std()),
    }


def _run_arm(
    arm: ArmSpec,
    *,
    dataset,
    target: np.ndarray,
    floor_a: np.ndarray,
    floor_b: np.ndarray,
    log: RunLog,
) -> RunRecord:
    """EN: train and evaluate one pure-loss arm. CN: 训练并评估一个纯损失臂。"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model_config = _model_config()
    if arm.kind == "drift":
        generator = build_generator(model_config, dim=2)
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
        trainer = DriftTrainer(generator, config, device="cpu")
        started = time.perf_counter()
        result = trainer.fit(
            dataset,
            None,
            steps=STEPS,
            seed=SEED,
            batch_size=BATCH,
            device="cpu",
            hooks=(_LogHook(log),),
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
        drift = MeanFlowDriftConfig(
            weight=1.0,
            pair_mode=arm.kind,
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
            sampler=TimeSamplerConfig(
                kind="logit_normal",
                logit_mean=0.8,
                logit_std=0.8,
                pairing="conditional_uniform",
                off_diagonal_prob=0.5,
                min_time=0.05,
            ),
            pmf_weight=0.0,
            grad_clip=0.0,
            prediction="x",
            drift=drift,
        )
        trainer = MeanFlowTrainer(model, config, device="cpu")
        started = time.perf_counter()
        result = trainer.fit(
            dataset,
            None,
            steps=STEPS,
            seed=SEED,
            batch_size=BATCH,
            device="cpu",
            hooks=(_LogHook(log),),
        )
        seconds = time.perf_counter() - started
        ema = np.asarray(trainer.sample(EVAL_SAMPLES, seed=SEED + 7), dtype=np.float64)
        raw = np.asarray(
            _sample_raw_meanflow(trainer, EVAL_SAMPLES, seed=SEED + 7, dim=2),
            dtype=np.float64,
        )
        trainer_config = config
    metrics = _metrics(
        trainer,
        dataset=dataset,
        target=target,
        floor_a=floor_a,
        floor_b=floor_b,
        ema=ema,
        raw=raw,
        result=result,
        seconds=seconds,
    )
    np.savez(
        OUT / f"samples_{arm.name}.npz",
        target=target.astype(np.float32),
        ema=ema.astype(np.float32),
        raw=raw.astype(np.float32),
        seed=np.asarray(SEED, dtype=np.int64),
    )
    log.line(
        f"{arm.name}: energy {metrics['energy_ema']:.5f} "
        f"(floor {metrics['energy_floor']:.5f}), sliced W2 "
        f"{metrics['sliced_w2_ema']:.5f} (floor {metrics['sliced_w2_floor']:.5f}), "
        f"drift {metrics['drift_window']:.5f}, {seconds:.1f}s"
    )
    return RunRecord(
        study="one_step_pure_drift_8gaussians",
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
            "arm_kind": arm.kind,
        },
    )


def main() -> int:
    """EN: entry point. CN: 入口。"""
    OUT.mkdir(parents=True, exist_ok=True)
    log = RunLog(OUT / "run.log")
    try:
        log.line(
            f"pure drift 8-Gaussians: arms={[arm.name for arm in ARMS]}, steps={STEPS}, "
            f"batch={BATCH}, hidden={HIDDEN}, depth={DEPTH}, lr={LR:g}"
        )
        dataset = _dataset()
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
        records = [
            _run_arm(
                arm,
                dataset=dataset,
                target=target,
                floor_a=floor_a,
                floor_b=floor_b,
                log=log,
            )
            for arm in ARMS
        ]
        write_records(
            OUT / "records.json",
            records,
            provenance={
                "question": (
                    "do the pure IntermediateDrift and IntermediateMultiDrift losses train "
                    "8-Gaussians, compared with the drifting-paper loss?"
                ),
                "method": (
                    "DriftTrainer for Drift; MeanFlowTrainer(pmf_weight=0) for the two two-time "
                    "drift losses; no pMF term"
                ),
                "evaluation": (
                    "ambient energy distance and sliced W2 with target-to-target floors; "
                    "EMA and raw one-step samples"
                ),
                "caveat": (
                    "one seed and 5k steps; CPU 2-D toy; not an image-scale drift claim"
                ),
            },
        )
        log.line(f"saved {OUT / 'records.json'}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
