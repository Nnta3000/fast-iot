"""Model-aligned coupling (MAC) and its two endpoint costs.

EN: Model-aligned coupling (MAC) and its two endpoint costs. The cost averages the errors at the
two endpoints of the straight path:
`0.5 * (||v(x0,0) + x0 - x1||² + ||x0 + (v(x1,1) - x1)||²)`. `direct` is the literal broadcast
form used by tests; `fast` uses two Gram identities and is the production path. Both compute the
distances in float64. The plan is stop-grad: it is solved in NumPy on detached points.
CN: 模型对齐耦合（MAC）及其两个端点代价。代价在 `t=0` 与 `t=1` 两个端点误差上取平均：
`0.5 * (||v(x0,0) + x0 - x1||² + ||x0 + (v(x1,1) - x1)||²)`。`direct` 是逐元素广播的字面实现，
只用于测试；`fast` 用两次 Gram 恒等式，是生产路径。两者都在 float64 下计算距离。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from jaxtyping import Float

from ..config import PlanSolver
from ..contracts import CouplingContext, PairBatch, VelocityModel
from .base import (
    check_pools,
    gather_pairs,
    plan_entropy,
    require_batch_size,
    require_model,
    squared_euclidean,
    take_rows,
)
from .independent import IndependentCoupling
from .ot import emd_plan, sinkhorn_plan
from .sampling import sample_pairs, sample_rows


def _validate_points(
    x0: Float[torch.Tensor, "m d"],
    x1: Float[torch.Tensor, "n d"],
) -> None:
    """EN: both point batches must be 2-D with the same feature dimension.

    CN: 两个点批次必须都是二维且特征维相同。
    """
    if x0.ndim != 2 or x1.ndim != 2:
        raise ValueError(f"points must be 2-D, got {tuple(x0.shape)} and {tuple(x1.shape)}")
    if x0.shape[1] != x1.shape[1]:
        raise ValueError(f"point dimensions differ: {x0.shape[1]} and {x1.shape[1]}")


def _endpoint_residuals(
    model: VelocityModel,
    x0: Float[torch.Tensor, "m d"],
    x1: Float[torch.Tensor, "n d"],
) -> tuple[Float[torch.Tensor, "m d"], Float[torch.Tensor, "n d"]]:
    """EN: the two endpoint residuals, `left = v(x0,0) + x0` and `right = v(x1,1) - x1`.

    The time argument is the contract's `(batch,)` shape. The sign of `right` is what the t=1 term
    depends on: the residual is added to `x0`, i.e. the cost is `||x0 + right||²`, not
    `||x0 - right||²`.

    CN: 两个端点残差：`left = v(x0,0) + x0`，`right = v(x1,1) - x1`。时间参数使用契约的 `(batch,)` 形状。
    `right` 的符号决定 t=1 项：残差与 `x0` 相加，即代价为 `||x0 + right||²`，而不是 `||x0 - right||²`。
    """
    zero = torch.zeros(x0.shape[0], dtype=x0.dtype, device=x0.device)
    one = torch.ones(x1.shape[0], dtype=x1.dtype, device=x1.device)
    left = model(x0, zero) + x0
    right = model(x1, one) - x1
    return left, right


@torch.no_grad()
def mac_cost_direct(
    model: VelocityModel,
    x0: Float[torch.Tensor, "m d"],
    x1: Float[torch.Tensor, "n d"],
) -> Float[torch.Tensor, "m n"]:
    """EN: literal MAC cost: two broadcast squared-distance matrices, averaged, in float64.

    At `t=0` the pair error is `||(v(x0_i,0) + x0_i) - x1_j||²`; at `t=1` it is
    `||x0_i + (v(x1_j,1) - x1_j)||²`. This function exists so the factorized `mac_cost_fast` has an
    independent reference. It materialises an `m x n x d` difference, so it is a test-tool, not the
    production path.

    CN: 字面 MAC 代价：两个广播平方距离矩阵取平均，float64。`t=0` 的配对误差为
    `||(v(x0_i,0) + x0_i) - x1_j||²`；`t=1` 为 `||x0_i + (v(x1_j,1) - x1_j)||²`。它存在的目的是给
    因子化的 `mac_cost_fast` 提供独立参照。它会生成 `m x n x d` 的差值张量，因此只是测试工具，不是生产路径。
    """
    _validate_points(x0, x1)
    left, right = _endpoint_residuals(model, x0, x1)
    source = x0.double()
    target = x1.double()
    first = ((left.double()[:, None, :] - target[None, :, :]) ** 2).sum(dim=-1)
    second = ((source[:, None, :] + right.double()[None, :, :]) ** 2).sum(dim=-1)
    return 0.5 * (first + second)


@torch.no_grad()
def mac_cost_fast(
    model: VelocityModel,
    x0: Float[torch.Tensor, "m d"],
    x1: Float[torch.Tensor, "n d"],
) -> Float[torch.Tensor, "m n"]:
    """EN: factorized MAC cost with two Gram matrices, in float64.

    `0.5 * (D(left, x1) + D(x0, -right))`, where `D` is the squared-distance matrix from the Gram
    identity. This is algebraically identical to `mac_cost_direct` but costs `O(m n d)` time and
    `O(m n)` memory, with no `m n d` intermediate.

    CN: 用两次 Gram 矩阵因子化的 MAC 代价，float64：`0.5 * (D(left, x1) + D(x0, -right))`，其中 `D`
    是由 Gram 恒等式得到的平方距离矩阵。它与 `mac_cost_direct` 代数上相同，但时间为 `O(m n d)`、内存为
    `O(m n)`，没有 `m n d` 中间张量。
    """
    _validate_points(x0, x1)
    left, right = _endpoint_residuals(model, x0, x1)
    return 0.5 * (squared_euclidean(left, x1) + squared_euclidean(x0, -right))


@dataclass
class MACCoupling:
    """EN: model-aligned coupling: pair noise and data by the model's endpoint error.

    After `warmup` independent steps, the coupling draws a fresh sub-pool of at most `pool` points
    from each context pool, computes the MAC cost on it, solves a stop-grad plan (`emd` exact or
    `sinkhorn` soft) and samples one column per selected row. `pool=None` uses the whole context
    pool. `lam` is stored for the weighted trainer (MAC top-k); it does not change the plan here.

    CN: 经过 `warmup` 步独立热身之后，耦合从每个上下文池中新抽一个至多 `pool` 个点的子池，在其上计算
    MAC 代价，求解 stop-grad 计划（`emd` 精确或 `sinkhorn` 软计划），每个被选中的行取一列。`pool=None`
    使用整个上下文池。`lam` 供加权训练器（MAC top-k）使用；它不改变这里的计划。
    """

    reg: float = 0.5
    plan: PlanSolver = "sinkhorn"
    warmup: int = 0
    lam: float = 0.0
    pool: int | None = 256
    name: str = field(default="mac", init=False)

    def __post_init__(self) -> None:
        """EN: validate the plan solver and the non-negative knobs. CN: 校验计划求解器与非负参数。"""
        if self.reg <= 0.0:
            raise ValueError(f"reg must be > 0, got {self.reg}")
        if self.plan not in ("emd", "sinkhorn"):
            raise ValueError(f"unknown plan solver {self.plan!r}; expected 'emd' or 'sinkhorn'")
        if self.warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {self.warmup}")
        if self.lam < 0.0:
            raise ValueError(f"lam must be >= 0, got {self.lam}")
        if self.pool is not None and self.pool < 2:
            raise ValueError(f"pool must be >= 2 or None, got {self.pool}")

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: independent pairs during warmup, then MAC pairs from a stop-grad plan.

        CN: 热身期返回独立配对，之后返回来自 stop-grad 计划的 MAC 配对。
        """
        source_size, target_size, _ = check_pools(context)
        side = min(source_size, target_size) if self.pool is None else min(self.pool, source_size, target_size)
        require_batch_size(batch_size, available=side, what="MAC pool")
        if context.step < self.warmup:
            return IndependentCoupling().pairs(context, batch_size=batch_size)
        model = require_model(context)
        row_index = sample_rows(source_size, side, context.rng)
        column_index = sample_rows(target_size, side, context.rng)
        x0_pool = take_rows(context.x0_pool, row_index)
        x1_pool = take_rows(context.x1_pool, column_index)
        cost = mac_cost_fast(model, x0_pool, x1_pool)
        cost_matrix = cost.detach().cpu().numpy()
        if self.plan == "emd":
            plan = emd_plan(cost_matrix)
        else:
            plan = sinkhorn_plan(cost_matrix, reg=self.reg)
        rows, columns = sample_pairs(plan, context.rng, batch_size)
        return gather_pairs(
            x0_pool=x0_pool,
            x1_pool=x1_pool,
            rows=rows,
            columns=columns,
            device=context.device,
            detach=True,
            info={
                "plan_entropy": plan_entropy(plan),
                "plan_cost": float((plan * cost_matrix).sum()),
                "lam": float(self.lam),
                "pool": float(side),
            },
        )


@dataclass
class MACTopKCoupling(MACCoupling):
    """EN: MAC top-k reweighting (the paper's Eq. 8): keep all base pairs, upweight the best 30 %.

    `IndependentCoupling` supplies the base batch; the per-pair MAC error is the diagonal of the
    endpoint cost. The lowest `top_fraction` of pairs get weight `1 + lam`; the rest keep 1. This
    is a weighting rule, not a different plan: no OT solve is performed, and the weights are
    consumed by `WeightedCFMTrainer`.
    CN: MAC top-k 重加权（论文 Eq. 8）：保留全部基础配对，把最优 30% 的权重提高。基础批次由
    `IndependentCoupling` 提供；逐对 MAC 误差取端点代价的对角线。最低的 `top_fraction` 配对权重为
    `1 + lam`，其余为 1。这是加权规则，不是另一种计划：不做 OT 求解，权重由 `WeightedCFMTrainer` 消费。
    """

    top_fraction: float = 0.3
    name: str = field(default="mac_topk", init=False)

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: independent base pairs plus top-k weights. CN: 独立基础配对加 top-k 权重。"""
        base = IndependentCoupling().pairs(context, batch_size=batch_size)
        model = require_model(context)
        per_pair = torch.diagonal(mac_cost_fast(model, base.x0, base.x1))
        count = max(1, int(round(self.top_fraction * per_pair.shape[0])))
        best = torch.argsort(per_pair)[:count]
        weights = torch.ones_like(per_pair)
        weights[best] = 1.0 + float(self.lam)
        return PairBatch(x0=base.x0, x1=base.x1, weights=weights, info=dict(base.info))
