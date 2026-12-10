"""
EN: **Shared machinery for the coupling-headroom study.**

    Reuses the v2 flow-matching study rather than copying it: the data generators, `VelocityMLP`, the sliced-W2
    metric with its floor, trajectory straightness, mode diagnostics and the record utilities. Adds the pieces this
    study needs: an EMA model, exact/Sinkhorn pair samplers, the model-aligned error matrix, a teacher bank, and one
    evaluation function used by both stages.

CN: **耦合 headroom 研究的共享机制。** 复用 v2 flow-matching 研究而非复制：数据生成器、`VelocityMLP`、带下限的切片 W2、
轨迹直线度、模态诊断与记录工具。新增本研究的部件：EMA 模型、精确/Sinkhorn 配对采样、模型对齐误差矩阵、teacher bank，
以及两阶段共用的评估函数。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import ot
import torch
from torch import nn

from flow_matching.data.study import DIMENSIONS, dataset
from flow_matching.compat import EVAL_POINTS, VelocityMLP
from flow_matching.compat import mode_metrics as _mode_metrics
from flow_matching.compat import rollout as _rollout
from flow_matching.compat import sliced_w2 as _sliced_w2
from flow_matching.seeding import seed_int


__all__ = [
    "BATCH",
    "EMA",
    "MAC_REG",
    "TARGETS",
    "evaluate",
    "floor",
    "mac_error",
    "pot_pairs",
    "sample_rows",
    "sinkhorn_pairs",
    "target_dim",
    "teacher_bank",
]

BATCH = 256
MAC_REG = 0.5
TARGETS = ("eight_gaussians", "two_moons", "mixture_d8")
SEEDS = {"eight_gaussians": 10, "two_moons": 10, "mixture_d8": 5, "mixture_d32": 10}
NFE_GRID = (1, 2, 5, 10, 50)


class EMA:  # type: ignore[no-redef]
    """EN: adapter around `flow_matching.trainers.EMA`, whose `update` takes no model argument.
    CN: 对 `flow_matching.trainers.EMA` 的适配器；库的 `update` 不接受模型参数。"""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        from flow_matching.trainers.base import EMA as _LibraryEMA

        self._ema = _LibraryEMA(model, decay)
        self.decay = float(decay)
        self.model = self._ema.model

    @torch.no_grad()
    def update(self, model: nn.Module | None = None) -> None:
        """EN: update from the source model bound at construction (the argument is ignored).
        CN: 从构造时绑定的源模型更新（参数被忽略）。"""
        self._ema.update()


def target_dim(name: str) -> int:
    """EN: data dimension of a toy target. CN: 玩具目标的数据维度。"""
    return int(DIMENSIONS[name])


def floor(name: str) -> float:
    """EN: sliced-W2 floor, two fresh true samples at the evaluation size. CN: 切片 W2 下限，两个新的真实样本。"""
    first = dataset(name, EVAL_POINTS, 40001)
    second = dataset(name, EVAL_POINTS, 40002)
    return _sliced_w2(first, second, projections=512, seed=1)


def sample_rows(plan: np.ndarray, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """EN: `count` pairs from a (near-)doubly-stochastic plan, one column per chosen row. CN: 从（近）双随机计划中取 `count` 对，每行一列。"""
    rows = np.asarray(rng.choice(plan.shape[0], size=count, replace=False) if count < plan.shape[0]
                      else rng.permutation(plan.shape[0]), dtype=np.int64)
    columns = np.empty(count, dtype=np.int64)
    for position, row in enumerate(rows):
        weights = np.asarray(plan[row], dtype=np.float64)
        total = weights.sum()
        probabilities = weights / total if total > 0 else np.full(weights.size, 1.0 / weights.size)
        columns[position] = int(rng.choice(weights.size, p=probabilities))
    return rows, columns


def pot_pairs(cost: np.ndarray, rng: np.random.Generator, count: int = BATCH) -> tuple[np.ndarray, np.ndarray]:
    """EN: exact POT plan through the library, then `count` pairs. CN: 通过库求精确 POT 计划，再取 `count` 对。"""
    from flow_matching.couplings import emd_plan, sample_pairs

    return sample_pairs(emd_plan(cost), rng, count)


def sinkhorn_pairs(cost: np.ndarray, rng: np.random.Generator, *, reg: float = MAC_REG,
                   count: int = BATCH) -> tuple[np.ndarray, np.ndarray]:
    """EN: entropic plan (`reg` in the paper's units) on a square cost matrix, then `count` pairs. CN: 方代价矩阵上的熵正则计划（`reg` 用论文单位），再取 `count` 对。"""
    side = int(cost.shape[0])
    mass = np.full(side, 1.0 / side, dtype=np.float64)
    plan = np.asarray(ot.sinkhorn(mass, mass, cost, reg=float(reg), numItermax=200, stopThr=1e-6))
    return sample_rows(plan, count, rng)


@torch.no_grad()
def mac_error(model: VelocityMLP, x0: torch.Tensor, x1: torch.Tensor) -> np.ndarray:
    """EN: model-aligned endpoint cost via the library implementation. CN: 通过库实现计算模型对齐端点代价。"""
    from flow_matching.couplings import mac_cost_fast

    return mac_cost_fast(model, x0, x1).detach().cpu().numpy()


@torch.no_grad()
def teacher_bank(model: VelocityMLP, *, size: int, steps: int, seed: int, device: str
                 ) -> tuple[np.ndarray, np.ndarray, float]:
    """EN: `size` fresh noise points and the teacher's `steps`-Euler endpoints; returns noise, endpoints, seconds. CN: `size` 个新噪声点与 teacher 的 `steps` 步 Euler 终点；返回噪声、终点、耗时。"""
    generator = torch.Generator(device=device).manual_seed(seed_int("teacher-bank", seed))
    noise = torch.randn(size, model.dim, generator=generator, device=device)
    endpoints = noise.clone()
    started = time.perf_counter()
    for step in range(int(steps)):
        t = torch.full((size, 1), step / float(steps), device=device)
        endpoints = endpoints + model(endpoints, t) / float(steps)
    return noise.cpu().numpy(), endpoints.cpu().numpy(), float(time.perf_counter() - started)


def evaluate(model: VelocityMLP, *, name: str, seed: int, device: str) -> list[dict[str, float]]:
    """EN: sliced W2, straightness and mode diagnostics at the Euler grid. CN: Euler 网格上的切片 W2、直线度与模态诊断。"""
    rows: list[dict[str, float]] = []
    fresh = dataset(name, EVAL_POINTS, 30001 + seed)
    value_floor = floor(name)
    samples50, straightness = _rollout(model, nfe=50, sampler="euler", device=device, seed=seed + 1)
    weight_l1, mean_error, covariance_error = _mode_metrics(samples50, model.dim)
    for nfe in NFE_GRID:
        samples, _ = _rollout(model, nfe=nfe, sampler="euler", device=device, seed=seed + 1)
        rows.append({
            "sw2": _sliced_w2(samples, fresh, projections=512, seed=seed + 2),
            "floor_sw2": value_floor,
            "straightness": straightness,
            "mode_weight_l1": weight_l1,
            "mode_mean_error": mean_error,
            "mode_cov_error": covariance_error,
            "nfe": float(nfe),
        })
    return rows


def checkpoint_path(root: Path, name: str, arm: str, seed: int, steps: int) -> Path:
    """EN: one checkpoint per run. CN: 每次运行一个检查点。"""
    return root / f"{name}_{arm}_s{seed}_t{steps}.pt"
