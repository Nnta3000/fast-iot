"""Learned-cost coupling: a differentiable entropic plan.

EN: Learned-cost coupling with a differentiable entropic plan. `plan()` keeps the autograd graph so
the learned-cost trainer can optimise the cost network; `pairs()` returns hard-sampled pairs, which
are necessarily detached because sampling is discrete. The two are separate on purpose: the
differentiable object is the plan, never a surrogate pair.
CN: 学习代价耦合：可微熵正则计划。`plan()` 保留计算图，供 learned-cost 训练器对代价网络求梯度；`pairs()`
只返回硬采样后的配对，采样必然是离散的，故配对本身 detach。二者职责不同，不能混为一个“近似可微”的配对。
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from jaxtyping import Float

from ..contracts import CouplingContext, PairBatch
from .base import check_pools, gather_pairs, plan_entropy, require_batch_size, take_rows
from .sampling import sample_pairs, sample_rows

CostModel = Callable[
    [Float[torch.Tensor, "m d"], Float[torch.Tensor, "n d"]],
    Float[torch.Tensor, "m n"],
]


def sinkhorn_plan_torch(
    cost: Float[torch.Tensor, "m n"],
    *,
    reg: float,
    iters: int,
) -> Float[torch.Tensor, "m n"]:
    """EN: differentiable log-domain Sinkhorn with uniform marginals and scale-free `reg`.

    Every operation keeps the autograd graph: the centring, the kernel and the dual updates all
    depend on `cost`. `eps = reg * std(centred)` is taken from a detached copy, because the
    regularisation strength is a hyperparameter, not a quantity to differentiate. The iteration
    count is fixed so the gradient is the gradient of the unrolled computation.

    CN: 可微对数域 Sinkhorn，均匀边际，`reg` 无量纲。中心化、核与对偶更新都保留在计算图中，均依赖 `cost`。
    `eps = reg * std(centred)` 取自 detach 的副本，因为正则强度是超参数而非求导对象。迭代次数固定，故梯度是
    展开计算图的梯度。
    """
    if cost.ndim != 2:
        raise ValueError(f"cost must be 2-D, got shape {tuple(cost.shape)}")
    if cost.shape[0] < 1 or cost.shape[1] < 1:
        raise ValueError(f"cost must be non-empty, got shape {tuple(cost.shape)}")
    if not torch.is_floating_point(cost):
        raise TypeError(f"cost must be floating point, got {cost.dtype}")
    if reg <= 0.0:
        raise ValueError(f"reg must be > 0, got {reg}")
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    side_source, side_target = int(cost.shape[0]), int(cost.shape[1])
    centred = (
        cost
        - cost.mean(dim=1, keepdim=True)
        - cost.mean(dim=0, keepdim=True)
        + cost.mean()
    )
    # EN: match the ported `_sinkhorn_grad`: sample standard deviation, detached because the
    # regularisation strength is a hyperparameter. A 1x1 cost is constant after centring.
    # CN: 与移植来的 `_sinkhorn_grad` 一致：样本标准差，取自 detach，因为正则强度是超参数。1x1 代价中心化后为常数。
    detached = centred.detach()
    if detached.numel() > 1:
        scale = detached.std(unbiased=True).clamp_min(1.0e-12)
    else:
        scale = torch.ones((), dtype=cost.dtype, device=cost.device)
    kernel = -centred / (float(reg) * scale)
    log_row_mass = -math.log(side_source)
    log_column_mass = -math.log(side_target)
    dual_source = torch.zeros(side_source, dtype=cost.dtype, device=cost.device)
    dual_target = torch.zeros(side_target, dtype=cost.dtype, device=cost.device)
    for _ in range(int(iters)):
        dual_source = log_row_mass - torch.logsumexp(kernel + dual_target[None, :], dim=1)
        dual_target = log_column_mass - torch.logsumexp(kernel + dual_source[:, None], dim=0)
    plan = torch.exp(kernel + dual_source[:, None] + dual_target[None, :])
    if not torch.isfinite(plan).all():
        raise FloatingPointError("learned-cost Sinkhorn produced a non-finite plan")
    total = float(plan.detach().sum())
    if abs(total - 1.0) > 1.0e-2:
        raise FloatingPointError(f"learned-cost Sinkhorn plan is not normalised: total mass {total:.6f}")
    return plan


class LearnedCostCoupling:
    """EN: entropic coupling under a differentiable cost network.

    The constructor takes the cost callable explicitly (`(x0_pool, x1_pool) -> m x n` cost). There
    is no default cost and no silent fallback to the MAC or W2 cost: forgetting to pass one is a
    configuration error. `plan()` is differentiable; `pairs()` samples a fresh sub-pool of at most
    `pool` points, solves the plan detached, and returns hard pairs for the velocity update.

    CN: 可微代价网络下的熵正则耦合。构造函数显式接收代价可调用对象（`(x0_pool, x1_pool) -> m x n`）。
    没有默认代价，也不会静默退回 MAC 或 W2 代价：忘记传入就是配置错误。`plan()` 可微；`pairs()` 抽取
    至多 `pool` 个点的新子池，detach 求解计划，并返回用于速度更新的硬配对。
    """

    name: str

    def __init__(
        self,
        cost: CostModel,
        *,
        reg: float = 0.5,
        iters: int = 50,
        pool: int | None = 256,
    ) -> None:
        if not callable(cost):
            raise TypeError("LearnedCostCoupling needs a callable cost model; pass cost=<callable>")
        if reg <= 0.0:
            raise ValueError(f"reg must be > 0, got {reg}")
        if iters < 1:
            raise ValueError(f"iters must be >= 1, got {iters}")
        if pool is not None and pool < 2:
            raise ValueError(f"pool must be >= 2 or None, got {pool}")
        self.name = "learned_cost"
        self.cost: CostModel = cost
        self.reg: float = float(reg)
        self.iters: int = int(iters)
        self.pool: int | None = pool

    def plan(
        self,
        x0_pool: Float[torch.Tensor, "m d"],
        x1_pool: Float[torch.Tensor, "n d"],
    ) -> Float[torch.Tensor, "m n"]:
        """EN: the differentiable entropic plan; gradients flow to the cost network's parameters.

        CN: 可微熵正则计划；梯度流向代价网络的参数。
        """
        cost = self.cost(x0_pool, x1_pool)
        expected = (int(x0_pool.shape[0]), int(x1_pool.shape[0]))
        if tuple(cost.shape) != expected:
            raise ValueError(f"cost model returned shape {tuple(cost.shape)}, expected {expected}")
        return sinkhorn_plan_torch(cost, reg=self.reg, iters=self.iters)

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: sample hard pairs from a detached version of the learned plan.

        The hard pairs are stop-grad; use `plan()` when a differentiable object is needed (the
        learned-cost trainer's cost objective).

        CN: 从学习计划的 detach 版本硬采样配对。硬配对为 stop-grad；需要可微对象时（learned-cost 训练器
        的代价目标）应调用 `plan()`。
        """
        source_size, target_size, _ = check_pools(context)
        side = min(source_size, target_size) if self.pool is None else min(self.pool, source_size, target_size)
        require_batch_size(batch_size, available=side, what="learned-cost pool")
        row_index = sample_rows(source_size, side, context.rng)
        column_index = sample_rows(target_size, side, context.rng)
        x0_pool = take_rows(context.x0_pool, row_index)
        x1_pool = take_rows(context.x1_pool, column_index)
        with torch.no_grad():
            plan_tensor = self.plan(x0_pool, x1_pool)
        plan = np.asarray(plan_tensor.detach().cpu().numpy(), dtype=np.float64)
        rows, columns = sample_pairs(plan, context.rng, batch_size)
        return gather_pairs(
            x0_pool=x0_pool,
            x1_pool=x1_pool,
            rows=rows,
            columns=columns,
            device=context.device,
            detach=True,
            info={"plan_entropy": plan_entropy(plan), "pool": float(side)},
        )
