"""
EN: **5k-step pixel-MeanFlow check on a projected noisy Swiss roll.**

    This is a toy check, not a paper reproduction. A 2-D Swiss roll is jittered in 2-D, then
    projected into `D` dimensions by a fixed column-orthogonal matrix. The model is the stated
    7-layer, 256-wide ReLU MLP with raw `(r, t, t-r)` features; training is 5 000 steps, batch
    512, and one-step generation is a single forward pass at `(r=0, t=1)`.

    The local dataset class exists because `DatasetSpec.noise` adds noise after projection; for
    `D > 2` that would put noise in the 512 ambient directions instead of the 2-D manifold. The
    study therefore generates the noisy roll in 2-D and projects it itself, leaving `src` alone.

CN: **在投影噪声 Swiss roll 上的 5k 步 pixel-MeanFlow 检查。** 这是 toy 检查，不是论文复现。
    二维 Swiss roll 先在二维空间加噪，再用固定列正交矩阵投影到 `D` 维；模型为 7 层、256 宽 ReLU MLP，
    使用原始 `(r,t,t-r)` 特征；训练 5,000 步、batch 512；一步生成是在 `(r=0,t=1)` 的一次前向。

    本地数据集类存在的原因是 `DatasetSpec.noise` 在投影后加噪；当 `D>2` 时噪声会进入 512 个环境方向，
    而不是二维流形。研究脚本因此在二维空间生成噪声 roll 再投影，不改 `src`。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll_5k.run \
        --dims 512 --predictions x --lr 3e-4 --tag lr3e-4
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float
from scipy.spatial import KDTree

from experiments.records import RunLog, RunRecord, write_records
from flow_matching.config import (
    DatasetSpec,
    MeanFlowTrainerConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import Dataset, MeanFlowPrediction, Split, TrainStats
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_mean_flow_model
from flow_matching.trainers import MeanFlowTrainer
from flow_matching.trainers.base import module_dtype

OUT: Path = Path("experiments/out/one_step/mean_flow_swiss_roll_5k")
DIMS: tuple[int, ...] = (2, 8, 16, 512)
PREDICTIONS: tuple[MeanFlowPrediction, ...] = ("x", "u")
STEPS: int = 5_000
BATCH: int = 512
SEED: int = 0
HIDDEN: int = 256
DEPTH: int = 7
TIME_FEATURES: int = 0
LR: float = 3.0e-4
EVAL_SAMPLES: int = 4_096
PROJECTIONS: int = 256
N_TRAIN: int = 20_000
SCALE: float = 0.2
NOISE_2D: float = 0.15


@dataclass
class NoisySwissRoll:
    """EN: 2-D noisy Swiss roll projected into `spec.dim` dimensions.
    CN: 二维噪声 Swiss roll，投影到 `spec.dim` 维。
    """

    spec: DatasetSpec
    projection: Float[np.ndarray, "dim 2"]
    scale: float = SCALE
    noise_2d: float = NOISE_2D

    def sample(
        self,
        n: int,
        *,
        split: Split,
        rng: np.random.Generator,
    ) -> Float[np.ndarray, "n d"]:
        """EN: draw `n` points; the noise is added in 2-D before projection.
        CN: 抽取 `n` 个点；噪声在投影前于二维空间加入。
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        if split not in ("train", "eval"):
            raise ValueError(f"unknown split {split!r}")
        u = rng.uniform(0.0, 1.0, size=n)
        angle = 1.5 * np.pi * (1.0 + 2.0 * u)
        points = np.stack([angle * np.cos(angle), angle * np.sin(angle)], axis=1)
        points = self.scale * points
        if self.noise_2d > 0.0:
            points = points + self.noise_2d * rng.normal(size=(n, 2))
        observed = points @ self.projection.T
        return np.ascontiguousarray(observed, dtype=np.float64)


def _projection(dim: int, seed: int) -> Float[np.ndarray, "dim 2"]:
    """EN: fixed column-orthonormal `dim x 2` projection; identity at `dim=2`.
    CN: 固定列正交 `dim x 2` 投影；`dim=2` 时取单位阵。
    """
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    if dim == 2:
        return np.eye(2, dtype=np.float64)
    rng = np.random.default_rng([int(seed), int(dim), 20260517])
    basis, _ = np.linalg.qr(rng.normal(size=(dim, 2)))
    return np.ascontiguousarray(basis[:, :2], dtype=np.float64)


class _LogHook:
    """EN: forward training statistics to the study log. CN: 把训练统计写入研究日志。"""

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
) -> Float[np.ndarray, "n d"]:
    """EN: sample from the raw weights rather than the EMA. CN: 用原始权重而非 EMA 采样。"""
    model = trainer.model
    was_training = model.training
    model.eval()
    try:
        dtype = module_dtype(model)
        generator = torch.Generator(device=trainer.device).manual_seed(int(seed))
        epsilon = torch.randn(
            (int(n), int(dim)), generator=generator, device=trainer.device, dtype=dtype
        )
        r = torch.zeros((int(n),), device=trainer.device, dtype=dtype)
        t = torch.ones((int(n),), device=trainer.device, dtype=dtype)
        with torch.no_grad():
            output = model(epsilon, r, t)
            x = epsilon - output if trainer.config.prediction == "u" else output
        return np.asarray(x.detach().cpu().numpy(), dtype=np.float64)
    finally:
        model.train(was_training)


def _subspace(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EN: target mean and first two PCA directions. CN: 目标均值与前两个 PCA 方向。"""
    mean = target.mean(axis=0)
    _, _, vh = np.linalg.svd(target - mean, full_matrices=False)
    return mean, vh[:2].T


def _residual(
    samples: np.ndarray,
    *,
    mean: np.ndarray,
    basis: np.ndarray,
) -> float:
    """EN: mean squared distance to the target's 2-D PCA subspace.
    CN: 到目标二维 PCA 子空间的均方距离。
    """
    centred = samples - mean
    projected = (centred @ basis) @ basis.T
    return float(((centred - projected) ** 2).sum(axis=1).mean())


def _curve_stats(
    samples: Float[np.ndarray, "n d"],
    *,
    projection: Float[np.ndarray, "dim 2"],
    tree: KDTree,
) -> tuple[float, float]:
    """EN: median/mean nearest-target distance in the known 2-D projection.
    CN: 在已知二维投影中的最近目标距离中位数/均值。
    """
    points = np.asarray(samples, dtype=np.float64) @ projection
    distances, _ = tree.query(points)
    return float(np.median(distances)), float(np.mean(distances))


def _run_one(
    dim: int,
    prediction: MeanFlowPrediction,
    *,
    dataset: Dataset,
    projection: Float[np.ndarray, "dim 2"],
    target: np.ndarray,
    target_mean: np.ndarray,
    target_basis: np.ndarray,
    target_2d: Float[np.ndarray, "n 2"],
    curve_tree: KDTree,
    floor_a: np.ndarray,
    floor_b: np.ndarray,
    lr: float,
    steps: int,
    tag: str,
    log: RunLog,
) -> tuple[RunRecord, Float[np.ndarray, "n d"], Float[np.ndarray, "n d"]]:
    """EN: train and evaluate one `(dim, prediction)` arm. CN: 训练并评估一个 `(dim, 预测)` 臂。"""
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
        lr=lr,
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
        steps=steps,
        seed=SEED,
        batch_size=BATCH,
        device="cpu",
        hooks=(_LogHook(log),),
    )
    seconds = time.perf_counter() - started
    ema = np.asarray(trainer.sample(EVAL_SAMPLES, seed=SEED + 7), dtype=np.float64)
    raw = _sample_raw(trainer, EVAL_SAMPLES, seed=SEED + 7, dim=dim)
    energy = EnergyDistance()
    sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
    history = [float(stats.loss) for stats in result.history]
    ema_median, ema_mean = _curve_stats(
        ema, projection=projection, tree=curve_tree
    )
    raw_median, raw_mean = _curve_stats(
        raw, projection=projection, tree=curve_tree
    )
    floor_median = float(np.median(curve_tree.query(target_2d, k=2)[0][:, 1]))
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
        "curve_nn_median_ema": ema_median,
        "curve_nn_mean_ema": ema_mean,
        "curve_nn_median_raw": raw_median,
        "curve_nn_mean_raw": raw_mean,
        "curve_nn_median_floor": floor_median,
        "final_loss": float(result.final_loss),
        "windowed_loss": float(np.mean(history[-5:])) if history else float("nan"),
        "train_seconds": float(seconds),
    }
    log.line(
        f"D={dim} {prediction}: energy {metrics['energy_ema']:.5f} "
        f"(floor {metrics['energy_floor']:.5f}), residual {metrics['residual_ema']:.3e}, "
        f"curve {metrics['curve_nn_median_ema']:.4f} (floor {metrics['curve_nn_median_floor']:.4f}), "
        f"loss {metrics['final_loss']:.4f}, {seconds:.1f}s"
    )
    record = RunRecord(
        study="one_step_mean_flow_swiss_roll_5k",
        geometry=f"swiss_roll_D{dim}",
        arm=f"mean_flow_{prediction}",
        k=dim,
        m=BATCH,
        draw=SEED,
        metrics=metrics,
        config={
            "dataset": asdict(dataset.spec),
            "noise_2d": NOISE_2D,
            "scale": SCALE,
            "projection": "identity" if dim == 2 else "seeded_qr",
            "model": asdict(model_config),
            "trainer": asdict(config),
            "dim": dim,
            "steps": steps,
            "eval_samples": EVAL_SAMPLES,
            "seed": SEED,
            "tag": tag,
            "loss_history": history,
        },
    )
    return record, ema, raw


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """EN: parse the small study CLI. CN: 解析研究脚本的命令行。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims", type=int, nargs="+", default=list(DIMS))
    parser.add_argument("--predictions", nargs="+", default=list(PREDICTIONS))
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--tag", type=str, default="main")
    args = parser.parse_args(argv)
    if any(dim < 2 for dim in args.dims):
        parser.error("--dims must all be >= 2")
    if any(prediction not in ("x", "u") for prediction in args.predictions):
        parser.error("--predictions must be x or u")
    if args.lr <= 0.0:
        parser.error("--lr must be positive")
    if args.steps < 1:
        parser.error("--steps must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    args = _parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    log = RunLog(OUT / f"run_{args.tag}.log")
    try:
        log.line(
            f"5k pMF Swiss roll: dims={tuple(args.dims)} predictions={tuple(args.predictions)} "
            f"steps={args.steps} batch={BATCH} lr={args.lr:g} hidden={HIDDEN} depth={DEPTH} "
            f"time_features={TIME_FEATURES} noise_2d={NOISE_2D:g} scale={SCALE:g}"
        )
        records: list[RunRecord] = []
        for dim in args.dims:
            projection = _projection(dim, SEED)
            dataset = NoisySwissRoll(
                spec=DatasetSpec(
                    kind="swiss_roll",
                    dim=dim,
                    n_train=N_TRAIN,
                    n_eval=EVAL_SAMPLES,
                    seed=SEED,
                ),
                projection=projection,
                scale=SCALE,
                noise_2d=NOISE_2D,
            )
            target = dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 1000)
            )
            floor_a = dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 2000)
            )
            floor_b = dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 3000)
            )
            target_mean, target_basis = _subspace(target)
            target_2d = target @ projection
            curve_tree = KDTree(target_2d)
            samples: dict[str, np.ndarray] = {}
            for prediction in args.predictions:
                record, ema, raw = _run_one(
                    dim,
                    prediction,
                    dataset=dataset,
                    projection=projection,
                    target=target,
                    target_mean=target_mean,
                    target_basis=target_basis,
                    target_2d=target_2d,
                    curve_tree=curve_tree,
                    floor_a=floor_a,
                    floor_b=floor_b,
                    lr=args.lr,
                    steps=args.steps,
                    tag=args.tag,
                    log=log,
                )
                records.append(record)
                samples[f"{prediction}_ema"] = np.asarray(ema, dtype=np.float32)
                samples[f"{prediction}_raw"] = np.asarray(raw, dtype=np.float32)
            snapshot = {
                "target": np.asarray(target, dtype=np.float32),
                "target_2d": np.asarray(target_2d, dtype=np.float32),
                "projection": np.asarray(projection, dtype=np.float32),
                "dim": np.asarray(dim, dtype=np.int64),
                "seed": np.asarray(SEED, dtype=np.int64),
                "noise_2d": np.asarray(NOISE_2D, dtype=np.float32),
                "scale": np.asarray(SCALE, dtype=np.float32),
                **samples,
            }
            np.savez(OUT / f"snapshots_{args.tag}_D{dim}.npz", **snapshot)
        write_records(
            OUT / f"records_{args.tag}.json",
            records,
            provenance={
                "question": (
                    "can x-prediction produce a usable one-step Swiss-roll sample at 5k steps?"
                ),
                "method": (
                    "pMF x/u, 7x256 ReLU MLP, raw (r,t,t-r), Adam, batch 512, "
                    "logit-normal (t,r) sampler, one-step at (r=0,t=1)"
                ),
                "evaluation": (
                    "energy distance and sliced W2 with target floors; residual to the target "
                    "2-D PCA subspace; nearest-target distance in the known 2-D projection"
                ),
                "caveat": (
                    "one seed; 5k steps; the noisy 2-D Swiss roll is a local study target; "
                    "this is a toy check, not a paper reproduction"
                ),
            },
        )
        log.line(f"saved {OUT / f'records_{args.tag}.json'}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
