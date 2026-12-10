"""Exact and entropic coupling plans.

EN: Exact and entropic coupling plans. Exact plans go through POT's network simplex `ot.emd`;
soft plans use a log-domain Sinkhorn with a scale-free regularisation
(`eps = reg * std(centred cost)`), so `reg` is dimensionless. Both use uniform marginals and
support rectangular problems. The two W2 couplings below are stop-grad by construction: plans are
solved in NumPy and only sampled indices touch the pools.
CN: 精确与熵正则耦合计划。精确计划用 POT 的网络单纯形 `ot.emd`；软计划用对数域 Sinkhorn，正则强度
相对代价尺度（`eps = reg * std(centred cost)`），因此 `reg` 无量纲。两者都使用均匀边际，并支持非方阵。
"""

from __future__ import annotations

import math

import numpy as np
import ot
import torch
from jaxtyping import Float
from scipy.special import logsumexp

from ..config import PlanSolver
from ..contracts import CouplingContext, PairBatch
from .base import (
    check_pools,
    gather_pairs,
    plan_entropy,
    require_batch_size,
    squared_euclidean,
    take_rows,
)
from .sampling import sample_pairs, sample_rows

_DEFAULT_EMD_ITERATIONS = 2_000_000


def _validate_cost(cost: Float[np.ndarray, "m n"]) -> None:
    """EN: a transport cost must be a finite, non-empty 2-D matrix; signs are allowed.

    CN: 传输代价必须是有限、非空的二维矩阵；允许负值。
    """
    if cost.ndim != 2:
        raise ValueError(f"cost must be 2-D, got shape {tuple(cost.shape)}")
    if cost.shape[0] < 1 or cost.shape[1] < 1:
        raise ValueError(f"cost must be non-empty, got shape {tuple(cost.shape)}")
    if not np.isfinite(cost).all():
        raise ValueError("cost contains non-finite entries")


def _check_marginals(
    plan: Float[np.ndarray, "m n"],
    *,
    row_mass: Float[np.ndarray, "m"],
    column_mass: Float[np.ndarray, "n"],
    tolerance: float,
    solver: str,
) -> None:
    """EN: raise when a solver returned a plan whose marginals are not the requested ones.

    CN: 当求解器返回的计划边际与请求不符时抛错。
    """
    if not np.isfinite(plan).all():
        raise FloatingPointError(f"{solver} produced a non-finite plan")
    if plan.shape != (row_mass.size, column_mass.size):
        raise RuntimeError(f"{solver} produced plan shape {plan.shape}, expected {(row_mass.size, column_mass.size)}")
    if (plan < -tolerance).any():
        raise RuntimeError(f"{solver} produced a negative plan entry")
    row_error = float(np.abs(plan.sum(axis=1) - row_mass).max())
    column_error = float(np.abs(plan.sum(axis=0) - column_mass).max())
    if row_error > tolerance or column_error > tolerance:
        raise RuntimeError(
            f"{solver} did not match its marginals: row error {row_error:.3e}, "
            f"column error {column_error:.3e}, tolerance {tolerance:.1e}"
        )


def emd_plan(
    cost: Float[np.ndarray, "m n"],
    *,
    num_iter_max: int = _DEFAULT_EMD_ITERATIONS,
) -> Float[np.ndarray, "m n"]:
    """EN: exact OT plan with uniform marginals via POT's network simplex.

    The plan solves `min <plan, cost>` subject to row sums `1/m`, column sums `1/n` and
    `plan >= 0`. It is solved in float64 on the CPU; POT is deterministic for a fixed cost. The
    marginals are checked after the solve, so a silent iteration-limit failure becomes a clear
    error.

    CN: 均匀边际下的精确 OT 计划，使用 POT 网络单纯形。计划在行和 `1/m`、列和 `1/n`、`plan >= 0` 的约束下
    最小化 `<plan, cost>`。在 CPU 以 float64 求解；固定代价下 POT 是确定的。求解后检查边际，避免迭代上限
    导致的静默失败。
    """
    matrix = np.asarray(cost, dtype=np.float64)
    _validate_cost(matrix)
    if num_iter_max < 1:
        raise ValueError(f"num_iter_max must be >= 1, got {num_iter_max}")
    side_source, side_target = matrix.shape
    row_mass = np.full(side_source, 1.0 / side_source, dtype=np.float64)
    column_mass = np.full(side_target, 1.0 / side_target, dtype=np.float64)
    plan = np.asarray(
        ot.emd(row_mass, column_mass, matrix, numItermax=int(num_iter_max)),
        dtype=np.float64,
    )
    _check_marginals(
        plan,
        row_mass=row_mass,
        column_mass=column_mass,
        tolerance=1.0e-7,
        solver="ot.emd",
    )
    return plan


def sinkhorn_plan(
    cost: Float[np.ndarray, "m n"],
    *,
    reg: float = 0.5,
    iters: int = 200,
    tolerance: float = 1.0e-6,
    check_every: int = 10,
) -> Float[np.ndarray, "m n"]:
    """EN: entropic OT plan with uniform marginals in the log domain, scale-free `reg`.

    The cost is centred (adding row or column constants does not change a uniform-marginal plan)
    and `eps = reg * std(centred)`, so `reg` has the same meaning at every scale. The iteration
    stops when the row-marginal L1 error drops below `tolerance`; a non-finite or non-normalised
    plan raises instead of silently falling back to a uniform plan.

    CN: 对数域、均匀边际的熵正则 OT 计划，`reg` 无量纲。代价先中心化（加减行/列常数不改变均匀边际计划），
    `eps = reg * std(centred)`，故 `reg` 在任何尺度下含义相同。行边际 L1 误差低于 `tolerance` 时停止；计划
    非有限或未归一时抛错，而不是静默退化为均匀计划。
    """
    if reg <= 0.0:
        raise ValueError(f"reg must be > 0, got {reg}")
    if iters < 1:
        raise ValueError(f"iters must be >= 1, got {iters}")
    if check_every < 1:
        raise ValueError(f"check_every must be >= 1, got {check_every}")
    matrix = np.asarray(cost, dtype=np.float64)
    _validate_cost(matrix)
    side_source, side_target = matrix.shape
    row_mass = np.full(side_source, 1.0 / side_source, dtype=np.float64)
    column_mass = np.full(side_target, 1.0 / side_target, dtype=np.float64)

    diffuse = (
        matrix
        - matrix.mean(axis=1, keepdims=True)
        - matrix.mean(axis=0, keepdims=True)
        + matrix.mean()
    )
    # EN: the ported `_sinkhorn_log` uses the sample standard deviation (ddof=1); a 1x1 cost is
    # constant after centring, so any positive scale gives the uniform plan.
    # CN: 移植来的 `_sinkhorn_log` 使用样本标准差（ddof=1）；1x1 代价中心化后为常数，任意正尺度都给出均匀计划。
    scale = max(float(diffuse.std(ddof=1)), 1.0e-12) if diffuse.size > 1 else 1.0
    kernel = -diffuse / (float(reg) * scale)
    log_row_mass = math.log(row_mass[0])
    log_column_mass = math.log(column_mass[0])
    dual_source = np.zeros(side_source, dtype=np.float64)
    dual_target = np.zeros(side_target, dtype=np.float64)
    for iteration in range(1, int(iters) + 1):
        dual_source = log_row_mass - np.asarray(
            logsumexp(kernel + dual_target[None, :], axis=1), dtype=np.float64
        )
        dual_target = log_column_mass - np.asarray(
            logsumexp(kernel + dual_source[:, None], axis=0), dtype=np.float64
        )
        if iteration % int(check_every) == 0 or iteration == int(iters):
            plan = np.exp(kernel + dual_source[:, None] + dual_target[None, :])
            row_error = float(np.abs(plan.sum(axis=1) - row_mass).sum())
            if row_error < float(tolerance):
                break
    plan = np.exp(kernel + dual_source[:, None] + dual_target[None, :])
    if not np.isfinite(plan).all():
        raise FloatingPointError("sinkhorn produced a non-finite plan")
    if (plan < 0.0).any():
        raise FloatingPointError("sinkhorn produced a negative plan entry")
    total = float(plan.sum())
    if abs(total - 1.0) > 1.0e-6:
        raise FloatingPointError(f"sinkhorn plan is not normalised: total mass {total:.12f}")
    return plan


class OTPoolCoupling:
    """EN: exact or entropic OT on a fresh sub-pool of the context pools; stop-grad.

    Each call draws `pool` points from each context pool without replacement (or every point when
    the pool is smaller), solves the transport problem on that sub-pool and samples one column per
    selected row. Because the draw is fresh, a full training-set context gives the fresh-pool arm;
    a context pool that is already `pool` points gives the fixed-pool arm up to a relabelling. Plans
    are solved in NumPy on detached points, so the returned pairs carry no gradient.

    CN: 每次从上下文池中不放回地抽 `pool` 个点（池更小时用全部），在子池上求解传输问题，每个被选中的行取
    一列。由于抽样是新的，完整训练集上下文给出“新池”臂；池本身已是 `pool` 个点时给出“固定池”臂（差一个
    重标号）。计划在 NumPy 中对 detach 的点求解，返回的配对不带梯度。
    """

    name: str

    def __init__(self, pool: int = 256, solver: PlanSolver = "sinkhorn", *, reg: float = 0.5) -> None:
        if pool < 2:
            raise ValueError(f"pool must be >= 2, got {pool}")
        if solver not in ("emd", "sinkhorn"):
            raise ValueError(f"unknown plan solver {solver!r}; expected 'emd' or 'sinkhorn'")
        if reg <= 0.0:
            raise ValueError(f"reg must be > 0, got {reg}")
        self.name = "ot_pool"
        self.pool: int = int(pool)
        self.solver: PlanSolver = solver
        self.reg: float = float(reg)

    def plan(
        self,
        x0_pool: Float[torch.Tensor, "n0 d"],
        x1_pool: Float[torch.Tensor, "n1 d"],
    ) -> Float[np.ndarray, "m n"]:
        """EN: solve the transport plan on exactly these points (a valid uniform-marginal coupling).

        CN: 恰好在这些点上求解传输计划（一个合法的均匀边际耦合）。
        """
        cost = squared_euclidean(x0_pool, x1_pool).cpu().numpy()
        if self.solver == "emd":
            return emd_plan(cost)
        return sinkhorn_plan(cost, reg=self.reg)

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: sample a fresh sub-pool, solve its plan, then sample `batch_size` pairs.

        CN: 抽取新子池、求其计划，再采样 `batch_size` 对。
        """
        source_size, target_size, _ = check_pools(context)
        side = min(self.pool, source_size, target_size)
        require_batch_size(batch_size, available=side, what="pool")
        row_index = sample_rows(source_size, side, context.rng)
        column_index = sample_rows(target_size, side, context.rng)
        x0_pool = take_rows(context.x0_pool, row_index)
        x1_pool = take_rows(context.x1_pool, column_index)
        plan = self.plan(x0_pool, x1_pool)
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


class GlobalOTCoupling:
    """EN: one exact OT plan between the first-seen pools, computed once and cached; stop-grad.

    The first call freezes both pools and the plan; every later call samples pairs from that cache,
    even if the context supplies different pools. That is the global-OT arm: the plan is a property
    of the fixed noise set and the full training set, not of the current minibatch.

    CN: 在首次见到的两个池之间解一次精确 OT 计划并缓存；stop-grad。首次调用冻结两个池与计划，之后即使上下
    文给出不同的池，也从缓存采样。这就是 global-OT 臂：计划属于固定噪声集与完整训练集，而不属于当前小批次。
    """

    name: str

    def __init__(self) -> None:
        self.name = "global_ot"
        self._x0_pool: Float[torch.Tensor, "n0 d"] | None = None
        self._x1_pool: Float[torch.Tensor, "n1 d"] | None = None
        self._plan: Float[np.ndarray, "m n"] | None = None

    def plan(
        self,
        x0_pool: Float[torch.Tensor, "n0 d"],
        x1_pool: Float[torch.Tensor, "n1 d"],
    ) -> Float[np.ndarray, "m n"]:
        """EN: solve the global plan on the first call and return the cached plan afterwards.

        CN: 首次调用求解全局计划，之后返回缓存的计划。
        """
        if self._plan is None:
            cost = squared_euclidean(x0_pool, x1_pool).cpu().numpy()
            self._plan = emd_plan(cost)
            self._x0_pool = x0_pool.detach()
            self._x1_pool = x1_pool.detach()
        return self._plan

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: sample rows and conditional columns from the cached global plan. CN: 从缓存的全局计划采样行与条件列。"""
        check_pools(context)
        plan = self.plan(context.x0_pool, context.x1_pool)
        if self._x0_pool is None or self._x1_pool is None:
            raise RuntimeError("global OT plan cache is inconsistent")  # pragma: no cover - defensive
        if (
            self._x0_pool.shape != context.x0_pool.shape
            or self._x1_pool.shape != context.x1_pool.shape
        ):
            raise ValueError(
                "global_ot freezes its pools at the first call; the context pool shape changed "
                f"from {(tuple(self._x0_pool.shape), tuple(self._x1_pool.shape))} to "
                f"{(tuple(context.x0_pool.shape), tuple(context.x1_pool.shape))}"
            )
        require_batch_size(batch_size, available=int(self._x0_pool.shape[0]), what="fixed noise pool")
        rows, columns = sample_pairs(plan, context.rng, batch_size)
        return gather_pairs(
            x0_pool=self._x0_pool,
            x1_pool=self._x1_pool,
            rows=rows,
            columns=columns,
            device=context.device,
            detach=True,
            info={"plan_entropy": plan_entropy(plan)},
        )
