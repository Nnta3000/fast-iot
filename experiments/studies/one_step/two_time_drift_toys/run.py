"""
EN: **Two-time drifting on the native 2-D toys.**

    Question: does adding the gradual `(r, t)` drift term to pMF improve the one-step
    distribution over pMF alone and over the `(0, 1)`-only control? The pMF batch is unchanged;
    a separate drift batch supplies one `(r, t)` per group and independent noised positives.
    The comparison holds the pMF sampler, model, budget and drift weight fixed.

    This is a small CPU study, not a reproduction of the paper's image experiments.

CN: **在原生 2-D toy 上检查两时间 drifting。** 问题：在 pMF 上加入渐进的 `(r,t)` 漂移项，是否比
    单独 pMF 或只在 `(0,1)` 的对照更好？pMF 批次保持不变；独立的漂移批次每组提供一个 `(r,t)` 和
    独立加噪的正样本。比较中固定 pMF 采样器、模型、预算与漂移权重。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.two_time_drift_toys.run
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
    LaplacianDriftConfig,
    MeanFlowDriftConfig,
    MeanFlowTrainerConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import TrainStats
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_mean_flow_model
from flow_matching.trainers import MeanFlowTrainer
from flow_matching.trainers.base import module_dtype

OUT: Path = Path("experiments/out/one_step/two_time_drift_toys")
TARGETS: tuple[str, ...] = ("two_moons", "checkerboard4")
STEPS: int = 5_000
SEED: int = 0
BATCH: int = 256
HIDDEN: int = 128
DEPTH: int = 3
TIME_FEATURES: int = 4
LR: float = 1e-4
GRAD_CLIP: float = 5.0
EVAL_SAMPLES: int = 4096
PROJECTIONS: int = 256
DRIFT_WEIGHT: float = 10.0
DRIFT_BATCH: int = 256
DRIFT_GROUP: int = 128
DRIFT_POSITIVES: int = 128
DRIFT_WARMUP: int = 500

ArmMode = Literal["none", "corner", "IntermediateDrift", "IntermediateMultiDrift"]


@dataclass(frozen=True)
class ArmSpec:
    """One comparison arm: pMF alone or pMF plus a drift-pair mode."""

    name: str
    drift_mode: ArmMode


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("pmf", "none"),
    ArmSpec("corner", "corner"),
    ArmSpec("IntermediateDrift", "IntermediateDrift"),
    ArmSpec("IntermediateMultiDrift", "IntermediateMultiDrift"),
)


class _LogHook:
    """Forward selected training statistics to the study log."""

    def __init__(self, log: RunLog) -> None:
        self.log = log

    def __call__(self, stats: TrainStats) -> None:
        extra = stats.extra
        self.log.line(
            f"step {stats.step}: total {stats.loss:.5e} "
            f"pmf {float(extra.get('pmf_loss', float('nan'))):.5e} "
            f"drift {float(extra.get('drift_loss', float('nan'))):.5e} "
            f"drift_norm {float(extra.get('drift_norm', float('nan'))):.4e} "
            f"grad {stats.grad_norm:.3e}"
        )


def _drift_config(mode: ArmMode) -> MeanFlowDriftConfig | None:
    """EN: build the drift configuration for one arm. CN: 构建一个臂的漂移配置。"""
    if mode == "none":
        return None
    pair_mode: Literal["corner", "IntermediateDrift", "IntermediateMultiDrift"] = mode
    return MeanFlowDriftConfig(
        weight=DRIFT_WEIGHT,
        pair_mode=pair_mode,
        batch_size=DRIFT_BATCH,
        group_size=DRIFT_GROUP,
        positives=DRIFT_POSITIVES,
        field_config=LaplacianDriftConfig(temperatures=(0.1, 0.5)),
        sampler=TimeSamplerConfig(
            kind="uniform",
            pairing="conditional_uniform",
            off_diagonal_prob=1.0,
            min_time=0.1,
            corner_prob=0.1,
        ),
        min_gap=0.05,
        r_zero_prob=0.1,
        warmup_steps=DRIFT_WARMUP,
    )


def _trainer_config(mode: ArmMode) -> MeanFlowTrainerConfig:
    """EN: the shared pMF config plus the arm's drift config. CN: 共享 pMF 配置加该臂漂移配置。"""
    return MeanFlowTrainerConfig(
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
        grad_clip=GRAD_CLIP,
        prediction="x",
        drift=_drift_config(mode),
    )


def _sample_raw(
    trainer: MeanFlowTrainer,
    n: int,
    *,
    seed: int,
    dim: int,
) -> np.ndarray:
    """EN: sample the raw weights at (r,t)=(0,1). CN: 在 (r,t)=(0,1) 从原始权重采样。"""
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


def _window(history: list[float], size: int = 5) -> float:
    """EN: mean of the last logged values. CN: 最后若干条日志的均值。"""
    if not history:
        return float("nan")
    return float(np.mean(history[-min(size, len(history)) :]))


def _run_one(
    target: str,
    arm: ArmSpec,
    *,
    out_dir: Path,
    log: RunLog,
) -> RunRecord:
    """EN: train and evaluate one (target, arm) cell. CN: 训练并评估一个 (目标, 臂) 单元。"""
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
    target_sample = np.asarray(
        dataset.sample(
            EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 1000)
        ),
        dtype=np.float64,
    )
    model_config = ModelConfig(
        kind="mlp",
        hidden=HIDDEN,
        depth=DEPTH,
        activation="silu",
        time_features=TIME_FEATURES,
    )
    model = build_mean_flow_model(model_config, dim=2, prediction="x")
    config = _trainer_config(arm.drift_mode)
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
        _sample_raw(trainer, EVAL_SAMPLES, seed=SEED + 7, dim=2), dtype=np.float64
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
    energy = EnergyDistance()
    sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
    history = result.history
    pmf_history = [
        float(stats.extra.get("pmf_loss", float("nan"))) for stats in history
    ]
    drift_history = [
        float(stats.extra.get("drift_loss", float("nan"))) for stats in history
    ]
    drift_norm_history = [
        float(stats.extra.get("drift_norm", float("nan"))) for stats in history
    ]
    metrics = {
        "energy_ema": float(energy(ema, target_sample)),
        "energy_raw": float(energy(raw, target_sample)),
        "energy_floor": float(energy(floor_a, floor_b)),
        "sliced_w2_ema": float(sliced(ema, target_sample)),
        "sliced_w2_raw": float(sliced(raw, target_sample)),
        "sliced_w2_floor": float(sliced(floor_a, floor_b)),
        "final_loss": float(result.final_loss),
        "pmf_window": _window(pmf_history),
        "drift_window": _window(drift_history),
        "drift_norm_window": _window(drift_norm_history),
        "pmf_final": float(result.metrics.get("pmf_loss", float("nan"))),
        "drift_final": float(result.metrics.get("drift_loss", float("nan"))),
        "sample_std_x": float(ema[:, 0].std()),
        "sample_std_y": float(ema[:, 1].std()),
        "train_seconds": float(seconds),
    }
    sample_path = out_dir / f"samples_{target}_{arm.name}.npz"
    np.savez(
        sample_path,
        target=target_sample.astype(np.float32),
        ema=ema.astype(np.float32),
        raw=raw.astype(np.float32),
        seed=np.asarray(SEED, dtype=np.int64),
    )
    log.line(
        f"{target} {arm.name}: energy {metrics['energy_ema']:.5f} "
        f"(floor {metrics['energy_floor']:.5f}), sliced W2 "
        f"{metrics['sliced_w2_ema']:.5f} (floor {metrics['sliced_w2_floor']:.5f}), "
        f"pmf {metrics['pmf_window']:.4f}, drift {metrics['drift_window']:.4f}, "
        f"{seconds:.1f}s"
    )
    return RunRecord(
        study="one_step_two_time_drift",
        geometry=target,
        arm=arm.name,
        k=2,
        m=BATCH,
        draw=SEED,
        metrics=metrics,
        config={
            "dataset": asdict(dataset.spec),
            "model": asdict(model_config),
            "trainer": asdict(config),
            "steps": STEPS,
            "eval_samples": EVAL_SAMPLES,
            "seed": SEED,
            "drift_weight": DRIFT_WEIGHT,
            "drift_batch": DRIFT_BATCH,
            "drift_group": DRIFT_GROUP,
            "drift_positives": DRIFT_POSITIVES,
            "drift_warmup": DRIFT_WARMUP,
        },
    )


def main() -> int:
    """EN: entry point. CN: 入口。"""
    out_dir = OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    try:
        log.line(
            f"two-time drift toys: targets={TARGETS}, arms={[arm.name for arm in ARMS]}, "
            f"steps={STEPS}, batch={BATCH}, hidden={HIDDEN}, depth={DEPTH}, lr={LR:g}, "
            f"drift_weight={DRIFT_WEIGHT:g}"
        )
        records: list[RunRecord] = []
        for target in TARGETS:
            for arm in ARMS:
                records.append(_run_one(target, arm, out_dir=out_dir, log=log))
        write_records(
            out_dir / "records.json",
            records,
            provenance={
                "question": (
                    "does the gradual (r,t) drift term improve one-step pMF over pMF alone "
                    "and over the (0,1)-only control?"
                ),
                "method": (
                    "pMF x-prediction plus a separate grouped two-time kernel drift batch; "
                    "one (r,t) per group, independent positives noised to r, features scaled "
                    "by the median pairwise positive distance"
                ),
                "evaluation": (
                    "ambient energy distance and sliced W2 with target-to-target floors; "
                    "EMA and raw one-step samples"
                ),
                "caveat": (
                    "one seed and 5k steps; CPU 2-D toys; not an image-scale drifting claim"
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
