"""
EN: **Diagnostic arms for the D=512 Swiss-roll pMF model.**

    Four controlled runs on the same target/model:
    - `corner10`: 10 % of training pairs at the exact inference corner (r=0,t=1);
    - `uniform10`: 10 % of pairs from a broad uniform-`t`, conditional-uniform-`r` mixture,
      approximating the paper's longer-training mixture;
    - `higher_lr`: Adam 1e-3 with gradient clipping, 10k steps;
    - `longer`: Adam 1e-4 with gradient clipping, 10k steps.

    Each arm reports one-step energy, residual to the target's 2-D subspace, windowed loss,
    sampler coverage and the mean-flow loss on five `(r,t)` regions. The region breakdown is the
    part that explains where the model is actually failing: the scalar training loss averages a
    tiny corner region with the much easier diagonal region.

CN: **D=512 Swiss-roll pMF 模型的诊断臂。** 同一目标/模型上做四个受控运行：
    - `corner10`：10% 训练配对放在精确推理角点 (r=0,t=1)；
    - `uniform10`：10% 配对来自宽泛的均匀 t、条件均匀 r 混合（近似论文长训练）；
    - `higher_lr`：Adam 1e-3 + 梯度裁剪，10k 步；
    - `longer`：Adam 1e-4 + 梯度裁剪，10k 步。
    每个臂报告一步 energy、到目标 2-D 子空间的残差、窗口损失、采样覆盖，以及五个 (r,t) 区域上的
    mean-flow 损失。区域分解解释了模型真正失败的位置：标量训练损失把极小的角点区域与容易的对角区域
    平均在一起。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.arms
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from flow_matching.config import (
    DatasetSpec,
    MeanFlowTrainerConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import Dataset
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_mean_flow_model
from flow_matching.trainers import MeanFlowTrainer
from flow_matching.trainers.mean_flow import sample_mean_flow_times

from .run import (
    BATCH,
    DEPTH,
    EVAL_SAMPLES,
    HIDDEN,
    OUT,
    PROJECTIONS,
    SEED,
    TIME_FEATURES,
    _residual,
    _sample_raw,
    _subspace,
)

D: int = 512
STEPS: int = 5_000
COVERAGE_SAMPLES: int = 200_000
REGION_SAMPLES: int = 2_048
REGIONS: tuple[str, ...] = ("diag", "corner", "offdiag_t1", "mid", "t0")


def _legacy_sampler(
    *,
    kind: Literal["logit_normal", "uniform"] = "logit_normal",
    corner_prob: float = 0.0,
) -> TimeSamplerConfig:
    """EN: the pre-refactor repo sampler, kept explicit for the old diagnostics.
    CN: 重构前的仓库采样器，在旧诊断中显式保留。"""
    return TimeSamplerConfig(
        kind=kind,
        logit_mean=0.8,
        logit_std=0.8,
        pairing="conditional_uniform",
        off_diagonal_prob=0.5,
        min_time=0.05,
        corner_prob=corner_prob,
    )


@dataclass(frozen=True)
class Arm:
    """One diagnostic configuration."""

    name: str
    steps: int
    lr: float
    sampler: TimeSamplerConfig
    grad_clip: float


ARMS: tuple[Arm, ...] = (
    Arm("corner10", STEPS, 1e-4, _legacy_sampler(corner_prob=0.1), 0.0),
    # Historical name; this is now a full uniform-marginal probe, not a 10% mixture.
    Arm("uniform10", STEPS, 1e-4, _legacy_sampler(kind="uniform"), 0.0),
    Arm("higher_lr", 10_000, 1e-3, _legacy_sampler(), 1.0),
    Arm("longer", 10_000, 1e-4, _legacy_sampler(), 1.0),
)


def _coverage(config: MeanFlowTrainerConfig) -> dict[str, float]:
    """EN: training-pair mass near the inference corner. CN: 推理角点附近的训练配对质量。"""
    generator = torch.Generator().manual_seed(SEED + 9)
    t, r = sample_mean_flow_times(
        COVERAGE_SAMPLES,
        config=config,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    return {
        "t_gt_0.95": float((t > 0.95).float().mean()),
        "t_gt_0.99": float((t > 0.99).float().mean()),
        "corner": float(((t > 0.95) & (r < 0.05)).float().mean()),
        "r_eq_t": float((r == t).float().mean()),
        "t_mean": float(t.mean()),
        "r_mean": float(r.mean()),
    }


def _region_batch(
    region: str,
    *,
    dataset: Dataset,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sample `(z, r, t, v)` for one diagnostic region.

    EN: `diag` is the training diagonal, `corner` is the exact one-step inference point,
    `offdiag_t1` is the near-noise off-diagonal band, `mid` is the bulk, and `t0` is near data.
    CN: `diag` 是训练对角线，`corner` 是精确一步推理点，`offdiag_t1` 是靠近噪声的离对角带，
    `mid` 是主体区域，`t0` 是靠近数据的一侧。
    """
    rng = np.random.default_rng(SEED + 1234)
    x = torch.as_tensor(
        dataset.sample(REGION_SAMPLES, split="train", rng=rng),
        dtype=dtype,
        device=device,
    )
    epsilon = torch.randn(
        (REGION_SAMPLES, D), generator=generator, device=device, dtype=dtype
    )
    if region == "diag":
        t = torch.sigmoid(
            0.8
            + 0.8
            * torch.randn(REGION_SAMPLES, generator=generator, device=device, dtype=dtype)
        ).clamp(min=0.05, max=1.0)
        r = t.clone()
    elif region == "corner":
        t = torch.ones(REGION_SAMPLES, device=device, dtype=dtype)
        r = torch.zeros(REGION_SAMPLES, device=device, dtype=dtype)
    elif region == "offdiag_t1":
        t = 0.95 + 0.05 * torch.rand(
            REGION_SAMPLES, generator=generator, device=device, dtype=dtype
        )
        r = 0.5 * t * torch.rand(
            REGION_SAMPLES, generator=generator, device=device, dtype=dtype
        )
    elif region == "mid":
        t = 0.3 + 0.4 * torch.rand(
            REGION_SAMPLES, generator=generator, device=device, dtype=dtype
        )
        r = t * torch.rand(
            REGION_SAMPLES, generator=generator, device=device, dtype=dtype
        )
    elif region == "t0":
        t = 0.05 + 0.15 * torch.rand(
            REGION_SAMPLES, generator=generator, device=device, dtype=dtype
        )
        r = t * torch.rand(
            REGION_SAMPLES, generator=generator, device=device, dtype=dtype
        )
    else:
        raise ValueError(f"unknown region {region!r}")
    view_t = t[:, None]
    z = (1.0 - view_t) * x + view_t * epsilon
    v = epsilon - x
    return z, r, t, v


def _compound(
    trainer: MeanFlowTrainer,
    z: Tensor,
    r: Tensor,
    t: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return `(compound, u, jvp)` for the x-prediction model.

    EN: This mirrors `MeanFlowTrainer._mean_flow_loss` but keeps the per-sample values so the
    regions can be compared. `jvp` already includes the `(t-r)` weight.
    CN: 与 `MeanFlowTrainer._mean_flow_loss` 相同，但保留逐样本值以便比较区域；`jvp` 已包含
    `(t-r)` 权重。
    """
    model = trainer.model

    def u_fn(z_value: Tensor, r_value: Tensor, t_value: Tensor) -> Tensor:
        output = model(z_value, r_value, t_value)
        return (z_value - output) / t_value[:, None]

    v_inst = u_fn(z, t, t)
    jvp_result = torch.func.jvp(
        u_fn,
        (z, r, t),
        (v_inst.detach(), torch.zeros_like(r), torch.ones_like(t)),
    )
    u = jvp_result[0]
    dudt = jvp_result[1]
    jvp = (t - r)[:, None] * dudt.detach()
    return u + jvp, u, jvp


def _region_metrics(
    trainer: MeanFlowTrainer,
    dataset: Dataset,
) -> dict[str, float]:
    """EN: per-region mean-flow error and the size of each term. CN: 分区 mean-flow 误差与各项大小。"""
    trainer.model.eval()
    metrics: dict[str, float] = {}
    for region in REGIONS:
        z, r, t, v = _region_batch(
            region,
            dataset=dataset,
            generator=torch.Generator(device=trainer.device).manual_seed(SEED + 17),
            device=trainer.device,
            dtype=torch.float32,
        )
        compound, u, jvp = _compound(trainer, z, r, t)
        with torch.no_grad():
            error = (compound - v).square().mean(dim=1)
            u_error = (u - v).square().mean(dim=1)
            norm_v = v.square().mean(dim=1)
            cosine = (compound * v).sum(dim=1) / (
                compound.norm(dim=1) * v.norm(dim=1) + 1.0e-12
            )
            u_norm = u.square().mean(dim=1).sqrt().mean()
            jvp_norm = jvp.square().mean(dim=1).sqrt().mean()
        metrics[f"region_{region}_mse"] = float(error.mean())
        metrics[f"region_{region}_rel_mse"] = float(error.mean() / (norm_v.mean() + 1e-12))
        metrics[f"region_{region}_u_mse"] = float(u_error.mean())
        metrics[f"region_{region}_cos"] = float(cosine.mean())
        metrics[f"region_{region}_u_norm"] = float(u_norm)
        metrics[f"region_{region}_jvp_norm"] = float(jvp_norm)
    return metrics


def _train_arm(
    dataset: Dataset,
    target: np.ndarray,
    target_mean: np.ndarray,
    target_basis: np.ndarray,
    arm: Arm,
) -> dict[str, float]:
    """EN: train and evaluate one diagnostic arm. CN: 训练并评估一个诊断臂。"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = build_mean_flow_model(
        ModelConfig(
            kind="mlp",
            hidden=HIDDEN,
            depth=DEPTH,
            activation="relu",
            time_features=TIME_FEATURES,
        ),
        dim=D,
        prediction="x",
    )
    config = MeanFlowTrainerConfig(
        batch_size=BATCH,
        lr=arm.lr,
        log_every=500,
        sampler=arm.sampler,
        grad_clip=arm.grad_clip,
        prediction="x",
    )
    trainer = MeanFlowTrainer(model, config, device="cpu")
    started = time.perf_counter()
    result = trainer.fit(
        dataset,
        None,
        steps=arm.steps,
        seed=SEED,
        batch_size=BATCH,
        device="cpu",
    )
    seconds = time.perf_counter() - started
    ema = np.asarray(trainer.sample(EVAL_SAMPLES, seed=SEED + 7), dtype=np.float64)
    raw = np.asarray(
        _sample_raw(trainer, EVAL_SAMPLES, seed=SEED + 7, dim=D), dtype=np.float64
    )
    energy = EnergyDistance()
    sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
    history = [float(stats.loss) for stats in result.history]
    metrics = {
        "steps": float(arm.steps),
        "lr": float(arm.lr),
        "off_diagonal_prob": float(arm.sampler.off_diagonal_prob),
        "corner_prob": float(arm.sampler.corner_prob),
        "min_time": float(arm.sampler.min_time),
        "grad_clip": float(arm.grad_clip),
        "energy_ema": float(energy(ema, target)),
        "energy_raw": float(energy(raw, target)),
        "sliced_w2_ema": float(sliced(ema, target)),
        "sliced_w2_raw": float(sliced(raw, target)),
        "residual_ema": _residual(ema, mean=target_mean, basis=target_basis),
        "residual_raw": _residual(raw, mean=target_mean, basis=target_basis),
        "windowed_loss": float(np.mean(history[-5:])) if history else float("nan"),
        "final_loss": float(result.final_loss),
        "train_seconds": float(seconds),
    }
    metrics.update({f"coverage_{key}": value for key, value in _coverage(config).items()})
    metrics.update(_region_metrics(trainer, dataset))
    return metrics


def main() -> int:
    """EN: entry point. CN: 入口。"""
    dataset = build_dataset(
        DatasetSpec(kind="swiss_roll", dim=D, n_train=4096, n_eval=EVAL_SAMPLES, seed=SEED)
    )
    target = np.asarray(
        dataset.sample(EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 1000)),
        dtype=np.float64,
    )
    target_mean, target_basis = _subspace(target)
    results: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        print(
            f"\n=== {arm.name}: steps={arm.steps} lr={arm.lr:g} "
            f"kind={arm.sampler.kind} offdiag={arm.sampler.off_diagonal_prob:g} "
            f"corner={arm.sampler.corner_prob:g} clip={arm.grad_clip:g}"
        )
        result = _train_arm(dataset, target, target_mean, target_basis, arm)
        results[arm.name] = result
        print(
            f"{arm.name}: energy {result['energy_ema']:.5f} "
            f"residual {result['residual_ema']:.3e} "
            f"windowed loss {result['windowed_loss']:.5f} "
            f"corner coverage {result['coverage_corner']:.5f} "
            f"corner rel mse {result['region_corner_rel_mse']:.4f} "
            f"corner cos {result['region_corner_cos']:.4f} "
            f"{result['train_seconds']:.1f}s"
        )
    path = OUT / "diagnose_arms_D512.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nsaved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
