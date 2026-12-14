"""
EN: **MeanFlow on the projected Swiss-roll toy.**

    This is the paper's relevant low-dimensional-manifold test, not a reproduction of every
    paper detail. A standard 2-D Swiss roll is projected into D dimensions by a fixed
    column-orthonormal matrix. We train x-prediction and u-prediction with the same 7-layer,
    256-wide MLP and compare the one-step samples in ambient space, in the target's 2-D PCA
    plane, and by the residual to that plane.

CN: **MeanFlow 在投影 Swiss-roll toy 上的检查。** 这是论文相关的低维流形测试，不是所有论文细节的复现。
    标准 2-D Swiss roll 由固定列正交矩阵投影到 D 维；用相同的 7 层、256 宽 MLP 训练 x-prediction
    与 u-prediction，并在环境空间、目标 2-D PCA 平面以及到该平面的残差上比较一步样本。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.run
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.records import RunLog, RunRecord, write_records
from flow_matching.config import (
    DatasetSpec,
    MeanFlowTrainerConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import Dataset, MeanFlowPrediction, TrainStats
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_mean_flow_model
from flow_matching.trainers import MeanFlowTrainer
from flow_matching.trainers.base import module_dtype

OUT: Path = Path("experiments/out/one_step/mean_flow_swiss_roll")
DIMS: tuple[int, ...] = (2, 16, 512)
PREDICTIONS: tuple[MeanFlowPrediction, ...] = ("x", "u")
STEPS: int = 5_000
SEED: int = 0
BATCH: int = 256
HIDDEN: int = 256
DEPTH: int = 7
TIME_FEATURES: int = 4
LR: float = 1e-4
EVAL_SAMPLES: int = 4096
PROJECTIONS: int = 256


class _LogHook:
    """Forward `TrainStats` to the study log."""

    def __init__(self, log: RunLog) -> None:
        self.log = log

    def __call__(self, stats: TrainStats) -> None:
        self.log.line(
            f"step {stats.step}: loss {stats.loss:.6e} grad {stats.grad_norm:.3e} "
            f"t {stats.extra.get('t_mean', float('nan')):.3f} "
            f"r {stats.extra.get('r_mean', float('nan')):.3f}"
        )


def _sample_raw(
    trainer: MeanFlowTrainer,
    n: int,
    *,
    seed: int,
    dim: int,
) -> np.ndarray:
    """Sample from the raw weights rather than the EMA, for the EMA-lag diagnostic."""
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
            x = epsilon - output if trainer.config.prediction == "u" else output
        return x.detach().cpu().numpy()
    finally:
        model.train(was_training)


def _subspace(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Target mean and the first two right singular vectors of the centred target."""
    mean = target.mean(axis=0)
    centred = target - mean
    _, _, vh = np.linalg.svd(centred, full_matrices=False)
    return mean, vh[:2].T


def _residual(
    samples: np.ndarray,
    *,
    mean: np.ndarray,
    basis: np.ndarray,
) -> float:
    """Mean squared distance from samples to the target's 2-D affine subspace."""
    centred = samples - mean
    projected = (centred @ basis) @ basis.T
    return float(((centred - projected) ** 2).sum(axis=1).mean())


def _run_one(
    dim: int,
    prediction: MeanFlowPrediction,
    *,
    dataset: Dataset,
    target: np.ndarray,
    target_mean: np.ndarray,
    target_basis: np.ndarray,
    floor_a: np.ndarray,
    floor_b: np.ndarray,
    log: RunLog,
) -> tuple[RunRecord, np.ndarray, np.ndarray]:
    """Train one (D, prediction) arm and return its record and samples."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model_config = ModelConfig(
        kind="mlp",
        hidden=HIDDEN,
        depth=DEPTH,
        activation="relu",
        time_features=TIME_FEATURES,
    )
    model = build_mean_flow_model(model_config, dim=dim, prediction=prediction)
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
        prediction=prediction,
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
        _sample_raw(trainer, EVAL_SAMPLES, seed=SEED + 7, dim=dim), dtype=np.float64
    )
    energy = EnergyDistance()
    sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
    history = [float(stats.loss) for stats in result.history]
    metrics = {
        "energy_ema": float(energy(ema, target)),
        "energy_raw": float(energy(raw, target)),
        "energy_floor": float(energy(floor_a, floor_b)),
        "sliced_w2_ema": float(sliced(ema, target)),
        "sliced_w2_raw": float(sliced(raw, target)),
        "sliced_w2_floor": float(sliced(floor_a, floor_b)),
        "residual_ema": _residual(ema, mean=target_mean, basis=target_basis),
        "residual_raw": _residual(raw, mean=target_mean, basis=target_basis),
        "residual_floor": _residual(floor_a, mean=target_mean, basis=target_basis),
        "final_loss": float(result.final_loss),
        "windowed_loss": float(np.mean(history[-5:])) if history else float("nan"),
        "train_seconds": float(seconds),
    }
    log.line(
        f"D={dim} {prediction}: energy {metrics['energy_ema']:.5f} "
        f"(floor {metrics['energy_floor']:.5f}), residual {metrics['residual_ema']:.3e} "
        f"(raw {metrics['residual_raw']:.3e}), loss {metrics['final_loss']:.4f}, "
        f"{seconds:.1f}s"
    )
    record = RunRecord(
        study="one_step_mean_flow_swiss_roll",
        geometry=f"swiss_roll_D{dim}",
        arm=f"mean_flow_{prediction}",
        k=dim,
        m=BATCH,
        draw=SEED,
        metrics=metrics,
        config={
            "dataset": asdict(dataset.spec),
            "model": asdict(model_config),
            "trainer": asdict(config),
            "dim": dim,
            "steps": STEPS,
            "eval_samples": EVAL_SAMPLES,
            "seed": SEED,
            "loss_history": history,
        },
    )
    return record, ema, raw


def main() -> int:
    """EN: entry point. CN: 入口。"""
    out_dir = OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    try:
        log.line(
            f"MeanFlow Swiss roll: dims={DIMS}, predictions={PREDICTIONS}, "
            f"steps={STEPS}, batch={BATCH}, hidden={HIDDEN}, depth={DEPTH}, lr={LR}"
        )
        records: list[RunRecord] = []
        for dim in DIMS:
            dataset = build_dataset(
                DatasetSpec(
                    kind="swiss_roll",
                    dim=dim,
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
            target_mean, target_basis = _subspace(target)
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
            samples: dict[MeanFlowPrediction, tuple[np.ndarray, np.ndarray]] = {}
            for prediction in PREDICTIONS:
                record, ema, raw = _run_one(
                    dim,
                    prediction,
                    dataset=dataset,
                    target=target,
                    target_mean=target_mean,
                    target_basis=target_basis,
                    floor_a=floor_a,
                    floor_b=floor_b,
                    log=log,
                )
                records.append(record)
                samples[prediction] = (ema, raw)
            np.savez(
                out_dir / f"snapshots_D{dim}.npz",
                target=np.asarray(target, dtype=np.float32),
                x_ema=np.asarray(samples["x"][0], dtype=np.float32),
                x_raw=np.asarray(samples["x"][1], dtype=np.float32),
                u_ema=np.asarray(samples["u"][0], dtype=np.float32),
                u_raw=np.asarray(samples["u"][1], dtype=np.float32),
                dim=np.asarray(dim, dtype=np.int64),
                seed=np.asarray(SEED, dtype=np.int64),
            )
        write_records(
            out_dir / "records.json",
            records,
            provenance={
                "question": (
                    "does x-prediction stay on the projected Swiss-roll manifold and beat "
                    "u-prediction at high ambient dimension?"
                ),
                "method": (
                    "MeanFlowMLP, 7-layer 256-wide ReLU, x/u prediction, Adam 1e-4, 5k steps, "
                    "logit-normal (t,r) sampler, one-step sample at (r=0,t=1)"
                ),
                "evaluation": (
                    "ambient energy distance and sliced W2, plus residual to the target's 2-D "
                    "PCA subspace; raw and EMA samples"
                ),
                "caveat": (
                    "one seed and 5k steps; the exact paper sampler and initialization are not "
                    "reproduced; this is a diagnostic, not an ImageNet result"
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
