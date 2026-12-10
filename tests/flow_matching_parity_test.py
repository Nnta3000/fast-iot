"""Parity, sign and stop-grad tests across the MAC and learned-cost paths.

EN: The acceptance gates from the flow-matching spec that cross component boundaries: the literal
and factorized MAC costs agree on float64 inputs, the `t=1` endpoint residual enters with the
correct sign, MAC plans and pairs are stop-grad while the learned-cost plan is differentiable,
the legacy `common.mac_error` gives the same matrix as `mac_cost_direct`, and `sample_columns`
returns one valid column per row.

CN: 跨越组件边界的 flow-matching 验收门槛：字面与因子化 MAC 代价在 float64 输入上一致、`t=1` 端点
残差的符号正确、MAC 计划与配对是 stop-grad 而学习代价计划可微、旧版 `common.mac_error` 与
`mac_cost_direct` 给出相同矩阵，以及 `sample_columns` 每行返回一个合法列。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Float
from torch import nn

from flow_matching.contracts import CouplingContext
from flow_matching.couplings import (
    LearnedCostCoupling,
    MACCoupling,
    mac_cost_direct,
    mac_cost_fast,
    sample_columns,
)
from flow_matching.trainers import sinkhorn_plan_torch

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _EndpointVelocity(nn.Module):
    """EN: `v(x,t) = x W^T + b + t c`, a float64 model with non-zero endpoint residuals.

    The forward accepts `t` as either `(b,)` or `(b, 1)` so the same model can be passed to the
    library's `(b,)` contract and to the legacy headroom `mac_error`, which passes `(b, 1)`.

    CN: `v(x,t) = x W^T + b + t c`，float64，端点残差非零。前向接受 `(b,)` 或 `(b, 1)` 的 `t`，
    因此同一个模型既能满足库内 `(b,)` 契约，也能传给传入 `(b, 1)` 的旧版 headroom `mac_error`。
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.weight = nn.Parameter(
            torch.randn(dim, dim, generator=generator, dtype=torch.float64) * 0.3
        )
        self.bias = nn.Parameter(
            torch.randn(dim, generator=generator, dtype=torch.float64) * 0.1
        )
        self.time = nn.Parameter(
            torch.randn(dim, generator=generator, dtype=torch.float64) * 0.2
        )

    def forward(
        self,
        x: Float[torch.Tensor, "b d"],
        t: Float[torch.Tensor, " b"] | Float[torch.Tensor, "b 1"],
    ) -> Float[torch.Tensor, "b d"]:
        """EN: evaluate the velocity, flattening either accepted time shape. CN: 展平任一接受的时间形状后求速度。"""
        flat = t.reshape(-1).to(device=x.device, dtype=x.dtype)
        return x @ self.weight.T + self.bias + flat[:, None] * self.time


class _OneSidedVelocity(nn.Module):
    """EN: `v(x,0) = 0` and `v(x,1) = x + shift`, so the `t=1` residual is exactly `shift`.

    CN: `v(x,0) = 0` 且 `v(x,1) = x + shift`，因此 `t=1` 残差恰为 `shift`。
    """

    def __init__(self, shift: Float[torch.Tensor, " d"]) -> None:
        super().__init__()
        self.register_buffer("shift", shift.clone())

    def forward(
        self,
        x: Float[torch.Tensor, "b d"],
        t: Float[torch.Tensor, " b"],
    ) -> Float[torch.Tensor, "b d"]:
        """EN: linear ramp from zero at t=0 to `x + shift` at t=1. CN: 从 t=0 的零线性过渡到 t=1 的 `x+shift`。"""
        return t.reshape(-1, 1) * (x + self.shift[None, :])


class _QuadraticCost(nn.Module):
    """EN: a learnable diagonal ground cost returning a `(b, b)` matrix. CN: 可学习对角 ground cost，返回 `(b, b)`。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        x0: Float[torch.Tensor, "b d"],
        x1: Float[torch.Tensor, "b d"],
    ) -> Float[torch.Tensor, "b b"]:
        """EN: squared scaled differences, one row per source point. CN: 缩放后的平方差，每源点一行。"""
        difference = x0[:, None, :] - x1[None, :, :]
        scale = torch.exp(self.log_scale)
        return ((difference * scale) ** 2).sum(dim=-1)


def test_mac_direct_matches_fast_on_float64() -> None:
    """EN: the literal and factorized MAC costs agree to `< 1e-10` on float64 batches.

    CN: 字面与因子化 MAC 代价在 float64 批次上一致到 `< 1e-10`。
    """
    model = _EndpointVelocity(3)
    generator = torch.Generator().manual_seed(1)
    x0 = torch.randn(7, 3, generator=generator, dtype=torch.float64)
    x1 = torch.randn(9, 3, generator=generator, dtype=torch.float64)

    direct = mac_cost_direct(model, x0, x1)
    fast = mac_cost_fast(model, x0, x1)

    assert direct.dtype is torch.float64
    assert fast.dtype is torch.float64
    assert direct.shape == (7, 9)
    assert fast.shape == (7, 9)
    assert float((direct - fast).abs().max()) < 1.0e-10


def test_t1_term_adds_the_endpoint_residual() -> None:
    """EN: the `t=1` term is `||x0 + (v(x1,1) - x1)||^2`, not the minus-sign variant.

    The constructed model makes `right = v(x1,1) - x1` exactly `shift`, so the two candidate costs
    differ by `4 x0 . shift`; the explicit construction with `+` must match `mac_cost_direct` and
    the deliberate `-` variant must be strictly farther.

    CN: `t=1` 项是 `||x0 + (v(x1,1) - x1)||^2`，而不是减号版本。构造的模型令
    `right = v(x1,1) - x1` 恰为 `shift`，两种候选代价相差 `4 x0 . shift`；显式的加号构造必须与
    `mac_cost_direct` 一致，而故意使用减号的版本必须明显更远。
    """
    shift = torch.tensor([0.5, 0.5], dtype=torch.float64)
    model = _OneSidedVelocity(shift)
    x0 = torch.tensor(
        [[1.0, 0.0], [0.5, 0.5], [-0.2, 0.3], [0.8, -0.1]], dtype=torch.float64
    )
    x1 = torch.tensor(
        [[0.0, 1.0], [0.2, -0.4], [-0.3, 0.5], [0.1, 0.2], [0.7, -0.1], [-0.6, 0.4]],
        dtype=torch.float64,
    )

    direct = mac_cost_direct(model, x0, x1)
    zero = torch.zeros(x0.shape[0], dtype=torch.float64)
    one = torch.ones(x1.shape[0], dtype=torch.float64)
    left = model(x0, zero) + x0
    right = model(x1, one) - x1
    first = ((left[:, None, :] - x1[None, :, :]) ** 2).sum(dim=-1)
    correct = 0.5 * (first + ((x0[:, None, :] + right[None, :, :]) ** 2).sum(dim=-1))
    wrong = 0.5 * (first + ((x0[:, None, :] - right[None, :, :]) ** 2).sum(dim=-1))

    assert torch.allclose(right, shift.expand_as(right), atol=1.0e-12)
    assert torch.allclose(direct, correct, atol=1.0e-12, rtol=0.0)
    correct_error = float((direct - correct).abs().max())
    wrong_error = float((direct - wrong).abs().max())
    assert wrong_error > 0.5
    assert wrong_error > correct_error


def test_mac_pairs_and_cost_are_stop_grad() -> None:
    """EN: MAC costs, plans and pairs carry no gradient even when the input pools do.

    CN: 即使输入池需要梯度，MAC 代价、计划与配对也不携带梯度。
    """
    model = _EndpointVelocity(2)
    generator = torch.Generator().manual_seed(2)
    x0 = torch.randn(
        16, 2, generator=generator, dtype=torch.float64, requires_grad=True
    )
    x1 = torch.randn(
        16, 2, generator=generator, dtype=torch.float64, requires_grad=True
    )

    direct = mac_cost_direct(model, x0, x1)
    fast = mac_cost_fast(model, x0, x1)
    assert direct.requires_grad is False
    assert fast.requires_grad is False

    coupling = MACCoupling(reg=0.5, plan="sinkhorn", warmup=0, lam=0.3, pool=8)
    context = CouplingContext(
        x0_pool=x0,
        x1_pool=x1,
        model=model,
        step=0,
        rng=np.random.default_rng(0),
        device=torch.device("cpu"),
    )
    batch = coupling.pairs(context, batch_size=8)

    assert batch.x0.requires_grad is False
    assert batch.x1.requires_grad is False
    assert batch.x0.grad_fn is None
    assert batch.x1.grad_fn is None


def test_learned_cost_plan_is_differentiable() -> None:
    """EN: the learned-cost coupling's plan keeps the graph to the cost network.

    CN: 学习代价耦合的计划保留通往代价网络的图。
    """
    cost_model = _QuadraticCost(2)
    coupling = LearnedCostCoupling(cost_model, reg=0.5, iters=20, pool=None)
    generator = torch.Generator().manual_seed(3)
    x0 = torch.randn(12, 2, generator=generator)
    x1 = torch.randn(12, 2, generator=generator)

    plan = coupling.plan(x0, x1)

    assert plan.shape == (12, 12)
    assert plan.requires_grad is True
    plan.sum().backward()
    assert cost_model.log_scale.grad is not None
    assert float(cost_model.log_scale.grad.norm()) > 0.0

    # EN: the learned-cost trainer's public plan builder is differentiable as well.
    # CN: 学习代价训练器的公开计划构建函数同样可微。
    trainer_plan = sinkhorn_plan_torch(cost_model(x0, x1), reg=0.5, iters=20)
    assert trainer_plan.requires_grad is True
    assert bool(torch.isfinite(trainer_plan).all())


def test_legacy_mac_error_parity() -> None:
    """EN: `common.mac_error` and `mac_cost_direct` agree to `1e-6` on the same model and points.

    The legacy helper assumes a square pool (it builds the `t=1` vector from `x0`'s batch), which
    is exactly the MAC pool. Use float64 points so the comparison measures the formula, not float32
    rounding.

    CN: `common.mac_error` 与 `mac_cost_direct` 在同一模型与点上一致到 `1e-6`。旧版辅助函数假定方池
    （它用 `x0` 的批次构造 `t=1` 向量），这正是 MAC 池。使用 float64 点，使比较衡量公式而非 float32 舍入。
    """
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    legacy = pytest.importorskip(
        "experiments.studies.flow_matching_headroom.common",
        reason="the legacy headroom study is not importable in this checkout",
    )

    model = _EndpointVelocity(3)
    generator = torch.Generator().manual_seed(4)
    x0 = torch.randn(8, 3, generator=generator, dtype=torch.float64)
    x1 = torch.randn(8, 3, generator=generator, dtype=torch.float64)

    ours = mac_cost_direct(model, x0, x1)
    theirs = torch.as_tensor(legacy.mac_error(model, x0, x1))

    assert theirs.shape == ours.shape
    assert float((ours - theirs).abs().max()) < 1.0e-6


def test_sample_columns_returns_one_valid_column_per_row() -> None:
    """EN: `sample_columns` returns `m` indices, each in range and on positive plan mass.

    CN: `sample_columns` 返回 `m` 个下标，均在范围内且落在正计划质量上。
    """
    plan = np.asarray(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.5, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.5, 0.0, 0.5],
        ],
        dtype=np.float64,
    )

    columns = sample_columns(plan, np.random.default_rng(0))

    assert columns.shape == (plan.shape[0],)
    assert np.issubdtype(columns.dtype, np.integer)
    assert int(columns.min()) >= 0
    assert int(columns.max()) < plan.shape[1]
    assert bool((plan[np.arange(plan.shape[0]), columns] > 0.0).all())
