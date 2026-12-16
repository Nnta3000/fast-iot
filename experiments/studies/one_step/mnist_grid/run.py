"""
EN: **Pixel-space drift/pMF grid on MNIST.**

    Arms:
    - `Drift`: canonical time-free `DriftTrainer`;
    - `MeanFlowDrift`: pure corner drift at (0,1) on `MeanFlowMLP`;
    - `IntermediateDrift`, `IntermediateMultiDrift`: pure two-time drift losses;
    - `pMF`: pMF alone;
    - `pMF+Drift`, `pMF+IntermediateDrift`, `pMF+IntermediateMultiDrift`: hybrids.

    Identity pixels are used for every drift field; no CNN encoder. The pMF and drift time
    samplers are the paper defaults (`TimeSamplerConfig` logit-normal(-0.4, 1.0), sorted
    independent draws, off-diagonal 0.25; the drift sampler adds the corner mass). Every drift
    arm uses one 256-negative + 256-positive group and the explicit raw-pixel loss weighting
    (`loss_weighting="raw"`), matching `DriftTrainer`'s batch/loss scale at the corner. The
    driver supports running one or more arms at a time and merges them into `records.json`, so
    the study can be staged (Drift first, then pMF, then intermediates and combinations).

CN: **MNIST 像素空间 drift/pMF 网格。** 各臂定义同上；所有漂移场都使用恒等像素特征（无 CNN
    编码器）。pMF 与漂移时间采样器均使用论文默认值（`TimeSamplerConfig` logit-normal(-0.4, 1.0)、
    独立排序采样、非对角比例 0.25；漂移采样器额外加入角点质量）。驱动支持一次运行一个或多个臂并
    合并到 `records.json`，便于按 Drift、pMF、中间损失、组合的顺序分阶段运行。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.run \
        --arms Drift --steps 200 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from scipy.spatial.distance import pdist
from torch.utils.tensorboard import SummaryWriter

from experiments.records import RunLog, RunRecord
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
from flow_matching.metrics import PixelFID, RBFMMD
from flow_matching.models import build_generator, build_mean_flow_model
from flow_matching.trainers import DriftTrainer, MeanFlowTrainer
from flow_matching.trainers.base import module_dtype

OUT: Path = Path("experiments/out/one_step/mnist_grid")
MNIST_ROOT: str = "/home/agent/Documents/mnist"
TARGET: str = "mnist"
STEPS: int = 5_000
LR: float = 1.0e-3
SEED: int = 0
BATCH: int = 256
N_POS: int = 256
HIDDEN: int = 128
DEPTH: int = 3
TIME_FEATURES: int = 4
EVAL_SAMPLES: int = 2_048
DRIFT_BATCH: int = 256
DRIFT_GROUP: int = 256
DRIFT_POSITIVES: int = 256
# EN: relative temperatures (fraction of median pairwise pixel distance); matches the
# 8-Gaussians grid's 0.1 and 0.5 at median distance 2.83 after normalization.
# CN: 相对温度（中位两两像素距离的比例）；在归一化后与 8-Gaussians 网格的中位距离 2.83 上取
# 0.1 和 0.5 一致。
DRIFT_TEMP_RELATIVE: tuple[float, float] = (0.035, 0.177)

DriftMode = Literal["corner", "IntermediateDrift", "IntermediateMultiDrift"]


@dataclass(frozen=True)
class ArmSpec:
    """One MNIST grid arm."""

    name: str
    trainer: Literal["drift", "mean_flow"]
    pmf_weight: float
    drift_mode: DriftMode | None


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("Drift", "drift", 0.0, None),
    ArmSpec("pMF", "mean_flow", 1.0, None),
    ArmSpec("MeanFlowDrift", "mean_flow", 0.0, "corner"),
    ArmSpec("IntermediateDrift", "mean_flow", 0.0, "IntermediateDrift"),
    ArmSpec("IntermediateMultiDrift", "mean_flow", 0.0, "IntermediateMultiDrift"),
    ArmSpec("pMF+Drift", "mean_flow", 1.0, "corner"),
    ArmSpec("pMF+IntermediateDrift", "mean_flow", 1.0, "IntermediateDrift"),
    ArmSpec("pMF+IntermediateMultiDrift", "mean_flow", 1.0, "IntermediateMultiDrift"),
)
ARM_BY_NAME: dict[str, ArmSpec] = {arm.name: arm for arm in ARMS}


class _LogHook:
    """Forward training statistics to the study log and TensorBoard."""

    def __init__(
        self,
        log: RunLog,
        writer: SummaryWriter | None = None,
        run_name: str = "",
    ) -> None:
        self.log = log
        self.writer = writer
        self.run_name = run_name

    def __call__(self, stats: TrainStats) -> None:
        extra = stats.extra
        self.log.line(
            f"step {stats.step}: total {stats.loss:.5e} "
            f"pmf {float(extra.get('pmf_loss', 0.0)):.5e} "
            f"drift {float(extra.get('drift_loss', stats.loss)):.5e} "
            f"grad {stats.grad_norm:.3e}"
        )
        writer = self.writer
        if writer is not None:
            prefix = self.run_name
            writer.add_scalar(f"{prefix}/loss", stats.loss, stats.step)
            writer.add_scalar(f"{prefix}/grad_norm", stats.grad_norm, stats.step)
            writer.add_scalar(f"{prefix}/lr", stats.lr, stats.step)
            for key in ("pmf_loss", "drift_loss", "drift_norm"):
                if key in extra:
                    writer.add_scalar(
                        f"{prefix}/{key}", float(extra[key]), stats.step
                    )
            writer.flush()


def _dataset():
    """EN: MNIST dataset with an explicit root. CN: 显式根目录的 MNIST 数据集。"""
    return build_dataset(
        DatasetSpec(
            kind=TARGET,
            dim=784,
            n_train=60_000,
            n_eval=10_000,
            seed=SEED,
            root=MNIST_ROOT,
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


def _pMF_sampler() -> TimeSamplerConfig:
    """EN: paper-default pMF time sampler. CN: 论文默认 pMF 时间采样器。"""
    return TimeSamplerConfig()


def _drift_sampler() -> TimeSamplerConfig:
    """EN: paper-default drift sampler with corner mass. CN: 带角点质量的论文默认漂移采样器。"""
    return TimeSamplerConfig(off_diagonal_prob=1.0, corner_prob=0.1)


def _median_pixel_scale(dataset) -> float:
    """EN: median pairwise pixel distance on a small train sample. CN: 小训练样本上的中位像素距离。"""
    sample = dataset.sample(
        512, split="train", rng=np.random.default_rng(SEED + 123)
    ).astype(np.float64)
    distances = pdist(sample)
    value = float(np.median(distances))
    return max(value, 1.0e-6)


def _sample_raw_meanflow(
    trainer: MeanFlowTrainer, n: int, *, seed: int, dim: int
) -> np.ndarray:
    """EN: raw-weight one-step samples. CN: 原始权重一步采样。"""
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
    """EN: raw-weight one-step samples from DriftTrainer. CN: DriftTrainer 原始权重一步采样。"""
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


def _load_existing_records(out_dir: Path) -> dict[str, dict[str, object]]:
    """EN: load previous per-arm records for incremental runs. CN: 读取已有逐臂记录以支持增量运行。"""
    path = out_dir / "records.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not isinstance(rows, list):
        return {}
    result: dict[str, dict[str, object]] = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("arm"), str):
            raw_draw = row.get("draw", 0)
            draw = raw_draw if isinstance(raw_draw, int) else 0
            config = row.get("config")
            lr = 0.0
            if isinstance(config, dict):
                raw_lr = config.get("lr")
                if isinstance(raw_lr, (int, float)):
                    lr = float(raw_lr)
            result[_record_key(str(row["arm"]), draw, lr)] = dict(row)
    return result


def _record_key(arm_name: str, draw: int, lr: float) -> str:
    """EN: stable key for incremental record replacement. CN: 增量替换记录的稳定键。"""
    return f"{arm_name}__seed{draw}__lr{lr:g}"


def _save_records(out_dir: Path, existing: dict[str, dict[str, object]]) -> None:
    """EN: write merged records. CN: 写出合并后的记录。"""
    order = {arm.name: index for index, arm in enumerate(ARMS)}

    def sort_key(row: dict[str, object]) -> tuple[int, int, float]:
        arm_name = str(row.get("arm", ""))
        raw_draw = row.get("draw", 0)
        draw = raw_draw if isinstance(raw_draw, int) else 0
        config = row.get("config")
        lr = 0.0
        if isinstance(config, dict):
            raw_lr = config.get("lr")
            if isinstance(raw_lr, (int, float)):
                lr = float(raw_lr)
        return (order.get(arm_name, len(ARMS)), draw, lr)

    ordered = sorted(existing.values(), key=sort_key)
    payload = {
        "provenance": {
            "question": "pixel-space drift vs pMF vs intermediate drift losses on MNIST",
            "method": (
                "identity-pixel drift fields; shared 784x128x3 MLP; raw-unit uniform "
                "drift loss; 256+256 single-group drift batch; no feature encoder"
            ),
            "evaluation": (
                "identity-pixel RBF MMD (fixed real-real bandwidth), pixel FID, and "
                "small-classifier feature FID/coverage/confidence with floors"
            ),
            "caveat": (
                "three-seed screen (seeds 0-2); raw and EMA weights/samples; "
                "no human study and no independently labelled class-conditional evaluation"
            ),
        },
        "records": ordered,
    }
    (out_dir / "records.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def _metrics(
    *,
    result,
    ema: np.ndarray,
    raw: np.ndarray,
    target: np.ndarray,
    mmd_floor: float,
    fid_floor: float,
    mmd_bandwidth: float,
    seconds: float,
    device: torch.device,
    eval_samples: int,
    seed: int,
) -> dict[str, float]:
    """EN: compute identity-pixel MMD/FID and memory metrics. CN: 计算恒等像素 MMD/FID 与显存指标。"""
    mmd = RBFMMD(
        bandwidth=mmd_bandwidth, max_samples=eval_samples, seed=seed + 7
    )
    fid = PixelFID(max_samples=eval_samples, seed=seed + 7)
    finite = bool(np.isfinite(ema).all() and np.isfinite(raw).all())
    if finite:
        mmd_ema = mmd(ema, target)
        mmd_raw = mmd(raw, target)
        fid_ema = fid(ema, target)
        fid_raw = fid(raw, target)
    else:
        mmd_ema = mmd_raw = math.nan
        fid_ema = fid_raw = math.nan
    if device.type == "cuda":
        peak_allocated = float(torch.cuda.max_memory_allocated(device)) / 1.0e9
        peak_reserved = float(torch.cuda.max_memory_reserved(device)) / 1.0e9
    else:
        peak_allocated = peak_reserved = math.nan
    return {
        "mmd_ema": mmd_ema,
        "mmd_raw": mmd_raw,
        "mmd_floor": mmd_floor,
        "pixel_fid_ema": fid_ema,
        "pixel_fid_raw": fid_raw,
        "pixel_fid_floor": fid_floor,
        "final_loss": float(result.final_loss),
        "train_seconds": float(seconds),
        "gpu_peak_allocated_gb": peak_allocated,
        "gpu_peak_reserved_gb": peak_reserved,
    }


def _run_arm(
    arm: ArmSpec,
    *,
    out_dir: Path,
    dataset,
    target: np.ndarray,
    mmd_floor: float,
    fid_floor: float,
    mmd_bandwidth: float,
    log: RunLog,
    device: torch.device,
    steps: int,
    lr: float,
    seed: int,
    median_scale: float,
    eval_samples: int,
    tensorboard_writer: SummaryWriter | None = None,
) -> RunRecord:
    """EN: train and evaluate one arm. CN: 训练并评估一个臂。"""
    tag = f"{arm.name.replace('+', '_')}__seed{seed}__lr{lr:g}"
    torch.manual_seed(seed)
    np.random.seed(seed)
    model_config = _model_config()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if arm.trainer == "drift":
        model = build_generator(model_config, dim=784)
        config = DriftTrainerConfig(
            kind="drift",
            lr=lr,
            batch_size=BATCH,
            ema_decay=0.999,
            log_every=250,
            n_pos=N_POS,
            feature_kind="identity",
            field_config=LaplacianDriftConfig(
                temperatures=tuple(
                    value * median_scale for value in DRIFT_TEMP_RELATIVE
                )
            ),
        )
        trainer = DriftTrainer(model, config, device=str(device))
        started = time.perf_counter()
        result = trainer.fit(
            dataset,
            None,
            steps=steps,
            seed=seed,
            batch_size=BATCH,
            device=str(device),
            hooks=(_LogHook(log, tensorboard_writer, tag),),
        )
        seconds = time.perf_counter() - started
        ema = np.asarray(trainer.sample(eval_samples, seed=seed + 7), dtype=np.float64)
        raw = np.asarray(
            _sample_raw_drift(trainer, eval_samples, seed=seed + 7, dim=784),
            dtype=np.float64,
        )
        trainer_config = config
    else:
        model = build_mean_flow_model(model_config, dim=784, prediction="x")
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
                field_config=LaplacianDriftConfig(temperatures=DRIFT_TEMP_RELATIVE),
                sampler=_drift_sampler(),
                min_gap=0.05,
                r_zero_prob=0.1,
                warmup_steps=0,
                feature_kind="identity",
                loss_weighting="raw",
            )
        config = MeanFlowTrainerConfig(
            batch_size=BATCH,
            lr=lr,
            log_every=250,
            ema_decay=0.999,
            sampler=_pMF_sampler(),
            pmf_weight=arm.pmf_weight,
            grad_clip=0.0,
            prediction="x",
            drift=drift_config,
        )
        trainer = MeanFlowTrainer(model, config, device=str(device))
        started = time.perf_counter()
        result = trainer.fit(
            dataset,
            None,
            steps=steps,
            seed=seed,
            batch_size=BATCH,
            device=str(device),
            hooks=(_LogHook(log, tensorboard_writer, tag),),
        )
        seconds = time.perf_counter() - started
        ema = np.asarray(trainer.sample(eval_samples, seed=seed + 7), dtype=np.float64)
        raw = np.asarray(
            _sample_raw_meanflow(trainer, eval_samples, seed=seed + 7, dim=784),
            dtype=np.float64,
        )
        trainer_config = config
    metrics = _metrics(
        result=result,
        ema=ema,
        raw=raw,
        target=target,
        mmd_floor=mmd_floor,
        fid_floor=fid_floor,
        mmd_bandwidth=mmd_bandwidth,
        seconds=seconds,
        device=device,
        eval_samples=eval_samples,
        seed=seed,
    )
    if tensorboard_writer is not None:
        tensorboard_writer.add_scalar(f"{tag}/eval/mmd_raw", metrics["mmd_raw"], steps)
        tensorboard_writer.add_scalar(f"{tag}/eval/mmd_ema", metrics["mmd_ema"], steps)
        tensorboard_writer.add_scalar(
            f"{tag}/eval/pixel_fid_raw", metrics["pixel_fid_raw"], steps
        )
        tensorboard_writer.add_scalar(
            f"{tag}/eval/pixel_fid_ema", metrics["pixel_fid_ema"], steps
        )
        tensorboard_writer.add_scalar(f"{tag}/eval/final_loss", metrics["final_loss"], steps)
        tensorboard_writer.add_scalar(
            f"{tag}/eval/train_seconds", metrics["train_seconds"], steps
        )
        tensorboard_writer.flush()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    weights_dir = out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    weights_path = weights_dir / f"weights_{tag}.pt"
    torch.save(
        {
            "raw": {
                key: value.detach().cpu()
                for key, value in trainer.model.state_dict().items()
            },
            "ema": {
                key: value.detach().cpu()
                for key, value in trainer.ema.model.state_dict().items()
            },
            "arm": arm.name,
            "seed": seed,
            "lr": lr,
            "trainer_config": asdict(trainer_config),
        },
        weights_path,
    )
    log.line(f"saved raw+EMA weights {weights_path}")
    np.savez(
        out_dir / f"samples_{tag}.npz",
        target=target.astype(np.float32),
        ema=ema.astype(np.float32),
        raw=raw.astype(np.float32),
        seed=np.asarray(seed, dtype=np.int64),
    )
    log.line(
        f"{arm.name} (lr={lr:g}): MMD {metrics['mmd_ema']:.5f} "
        f"(floor {metrics['mmd_floor']:.5f}), pixel FID {metrics['pixel_fid_ema']:.5f} "
        f"(floor {metrics['pixel_fid_floor']:.5f}), loss {metrics['final_loss']:.4e}, "
        f"VRAM peak {metrics['gpu_peak_allocated_gb']:.2f} GB alloc/"
        f"{metrics['gpu_peak_reserved_gb']:.2f} GB reserved, {seconds:.1f}s"
    )
    return RunRecord(
        study="one_step_mnist_grid",
        geometry=TARGET,
        arm=arm.name,
        k=784,
        m=BATCH,
        draw=seed,
        metrics=metrics,
        config={
            "dataset": asdict(dataset.spec),
            "model": asdict(model_config),
            "trainer": asdict(trainer_config),
            "steps": steps,
            "eval_samples": eval_samples,
            "seed": seed,
            "lr": lr,
            "device": str(device),
            "median_pixel_scale": float(median_scale),
            "pmf_weight": arm.pmf_weight,
            "drift_mode": arm.drift_mode,
            "weights_file": str(weights_path.relative_to(out_dir)),
        },
    )


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", default=[arm.name for arm in ARMS])
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--eval-samples", type=int, default=EVAL_SAMPLES)
    args = parser.parse_args(argv)
    unknown = [name for name in args.arms if name not in ARM_BY_NAME]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; known: {[arm.name for arm in ARMS]}")
    if args.eval_samples < 2:
        raise SystemExit(f"--eval-samples must be >= 2, got {args.eval_samples}")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    tensorboard_dir = out_dir / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_writer = SummaryWriter(log_dir=str(tensorboard_dir))
    try:
        dataset = _dataset()
        target = np.asarray(
            dataset.sample(
                args.eval_samples, split="eval", rng=np.random.default_rng(args.seed + 1000)
            ),
            dtype=np.float64,
        )
        floor_a = np.asarray(
            dataset.sample(
                args.eval_samples, split="train", rng=np.random.default_rng(args.seed + 2000)
            ),
            dtype=np.float64,
        )
        floor_b = np.asarray(
            dataset.sample(
                args.eval_samples, split="train", rng=np.random.default_rng(args.seed + 3000)
            ),
            dtype=np.float64,
        )
        median_scale = _median_pixel_scale(dataset)
        started = time.perf_counter()
        mmd_bandwidth = float(
            np.median(np.concatenate([pdist(floor_a), pdist(floor_b)]))
        )
        mmd_floor = RBFMMD(
            bandwidth=mmd_bandwidth, max_samples=args.eval_samples, seed=args.seed + 7
        )(floor_a, floor_b)
        fid_floor = PixelFID(max_samples=args.eval_samples, seed=args.seed + 7)(
            floor_a, floor_b
        )
        log.line(
            f"floors: RBFMMD {mmd_floor:.5f}, pixel FID {fid_floor:.5f}, "
            f"MMD bandwidth {mmd_bandwidth:.3f} ({time.perf_counter() - started:.1f}s)"
        )
        log.line(
            f"MNIST grid: arms={args.arms}, steps={args.steps}, batch={BATCH}, "
            f"lr={args.lr:g}, device={device}, eval={args.eval_samples}, "
            f"median pixel pairwise distance={median_scale:.3f}"
        )
        existing = _load_existing_records(out_dir)
        for name in args.arms:
            arm = ARM_BY_NAME[name]
            record = _run_arm(
                arm,
                out_dir=out_dir,
                dataset=dataset,
                target=target,
                mmd_floor=mmd_floor,
                fid_floor=fid_floor,
                mmd_bandwidth=mmd_bandwidth,
                log=log,
                device=device,
                steps=args.steps,
                lr=args.lr,
                seed=args.seed,
                median_scale=median_scale,
                eval_samples=args.eval_samples,
                tensorboard_writer=tensorboard_writer,
            )
            existing[_record_key(arm.name, args.seed, args.lr)] = record.to_dict()
            _save_records(out_dir, existing)
        log.line(f"saved {out_dir / 'records.json'}")
        return 0
    finally:
        tensorboard_writer.close()
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
