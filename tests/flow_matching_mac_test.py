"""MAC parity, sign and stop-grad tests.

EN: MAC direct/fast parity, the t=1 sign and the stop-grad property. The parity test is the
acceptance gate from the flow-matching spec: `max |mac_cost_direct - mac_cost_fast| < 1e-10` on
float64 batches.
CN: MAC 的 direct/fast 一致性、t=1 符号与 stop-grad 测试。
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest
import torch
from torch import nn

from flow_matching.config import PlanSolver
from flow_matching.contracts import CouplingContext
from flow_matching.couplings import MACCoupling, mac_cost_direct, mac_cost_fast


class _ToyVelocity(nn.Module):
    """EN: deterministic float64 velocity with a linear time term and learnable parameters.

    CN: 带线性时间项与可学习参数的确定性 float64 速度场。
    """

    def __init__(self, dimension: int, *, seed: int = 0, dtype: torch.dtype = torch.float64) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(torch.randn(dimension, dimension, dtype=dtype, generator=generator) * 0.3)
        self.bias = nn.Parameter(torch.randn(dimension, dtype=dtype, generator=generator) * 0.1)
        self.time = nn.Parameter(torch.randn(dimension, dtype=dtype, generator=generator) * 0.2)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """EN: `v(x,t) = x W^T + b + t c`. CN: 速度场。"""
        return x @ self.weight.T + self.bias + t[:, None] * self.time


class _StepVelocity(nn.Module):
    """EN: `v(x,0) = 0` and `v(x,1) = end`, so the two endpoint terms can be separated exactly.

    CN: `v(x,0)=0` 且 `v(x,1)=end`，因此两个端点项可以被精确分离。
    """

    def __init__(self, end: torch.Tensor) -> None:
        super().__init__()
        self.end: torch.Tensor
        self.register_buffer("end", end)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """EN: zero at t=0, `end` at t=1. CN: t=0 为零，t=1 为 `end`。"""
        active = (t >= 0.5).to(dtype=x.dtype)[:, None]
        return active * self.end[None, :]


class _NoCallVelocity(nn.Module):
    """EN: a model that fails loudly if a coupling calls it during the warmup path. CN: 若热身期被调用即失败。"""

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """EN: always fail. CN: 总是失败。"""
        raise AssertionError("the model must not be called during MAC warmup")


def _context(
    x0: torch.Tensor,
    x1: torch.Tensor,
    *,
    model: nn.Module | None,
    step: int = 0,
    seed: int = 0,
) -> CouplingContext:
    """EN: one small CPU coupling context. CN: 一个小型 CPU 耦合上下文。"""
    return CouplingContext(
        x0_pool=x0,
        x1_pool=x1,
        model=model,
        step=step,
        rng=np.random.default_rng(seed),
        device=torch.device("cpu"),
    )


def test_mac_direct_matches_fast_in_float64() -> None:
    """EN: the parity gate: direct and fast agree to far better than 1e-10 on float64 batches.

    CN: 一致性门：float64 批次上 direct 与 fast 的差异远小于 1e-10。
    """
    model = _ToyVelocity(4, seed=0)
    x0 = torch.randn(6, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    x1 = torch.randn(5, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    direct = mac_cost_direct(model, x0, x1)
    fast = mac_cost_fast(model, x0, x1)
    assert direct.shape == (6, 5)
    assert fast.shape == (6, 5)
    assert direct.dtype == torch.float64
    assert fast.dtype == torch.float64
    maximum_abs_difference = float((direct - fast).abs().max())
    assert maximum_abs_difference < 1.0e-10, f"MAC parity is {maximum_abs_difference:.3e}, expected < 1e-10"


def test_mac_t1_error_adds_the_endpoint_residual() -> None:
    """EN: at t=1 the pair error is `||x0 + (v(x1,1) - x1)||²`, not `||x0 - (v(x1,1) - x1)||²`.

    With `v(x,0)=0` the t=0 half is `||x0 - x1||²`; the t=1 half is isolated by `_StepVelocity`.

    CN: t=1 的配对误差是 `||x0 + (v(x1,1) - x1)||²`，而不是 `||x0 - (v(x1,1) - x1)||²`。
    取 `v(x,0)=0` 时 t=0 半项为 `||x0 - x1||²`；t=1 半项由 `_StepVelocity` 隔离。
    """
    x0 = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    x1 = torch.tensor([[0.0, 2.0]], dtype=torch.float64)
    endpoint = torch.tensor([3.0, 0.0], dtype=torch.float64)
    model = _StepVelocity(endpoint)
    cost = mac_cost_direct(model, x0, x1)
    first_half = ((x0 - x1) ** 2).sum(dim=-1)
    correct_second_half = ((x0 + (endpoint[None, :] - x1)) ** 2).sum(dim=-1)
    wrong_second_half = ((x0 - (endpoint[None, :] - x1)) ** 2).sum(dim=-1)
    expected = 0.5 * (first_half + correct_second_half)
    assert torch.allclose(cost, expected, atol=1.0e-12, rtol=0.0)
    assert not torch.allclose(cost, 0.5 * (first_half + wrong_second_half), atol=1.0e-12, rtol=0.0)
    assert torch.equal(cost, mac_cost_fast(model, x0, x1))


def test_mac_costs_reject_mismatched_dimensions() -> None:
    """EN: a dimension mismatch is an error, not a broadcast. CN: 维度不匹配应报错，而不是广播。"""
    model = _ToyVelocity(3)
    x0 = torch.randn(2, 3, dtype=torch.float64)
    x1 = torch.randn(2, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="dimension"):
        mac_cost_direct(model, x0, x1)
    with pytest.raises(ValueError, match="dimension"):
        mac_cost_fast(model, x0, x1)


def test_mac_coupling_pairs_are_stop_grad() -> None:
    """EN: MAC pairs and the MAC cost carry no gradient; the plan is stop-grad.

    CN: MAC 配对与 MAC 代价都不带梯度；计划是 stop-grad。
    """
    model = _ToyVelocity(2, seed=3)
    x0 = torch.randn(12, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    x1 = torch.randn(12, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    coupling = MACCoupling(reg=0.5, plan="sinkhorn", warmup=0, lam=0.1)
    batch = coupling.pairs(_context(x0, x1, model=model, seed=6), batch_size=6)
    assert batch.x0.shape == (6, 2)
    assert batch.x1.shape == (6, 2)
    assert not batch.x0.requires_grad
    assert not batch.x1.requires_grad
    assert batch.x0.grad_fn is None
    assert batch.x1.grad_fn is None
    cost = mac_cost_fast(model, x0, x1)
    assert not cost.requires_grad
    assert all(parameter.grad is None for parameter in model.parameters())


def test_mac_emd_pairs_are_stop_grad() -> None:
    """EN: the exact-plan MAC path is stop-grad as well. CN: 精确计划的 MAC 路径同样是 stop-grad。"""
    model = _ToyVelocity(2, seed=7)
    x0 = torch.randn(10, 2, dtype=torch.float64)
    x1 = torch.randn(10, 2, dtype=torch.float64)
    coupling = MACCoupling(reg=0.5, plan="emd", warmup=0, lam=0.0)
    batch = coupling.pairs(_context(x0, x1, model=model, seed=8), batch_size=5)
    assert not batch.x0.requires_grad
    assert not batch.x1.requires_grad
    assert batch.info["plan_entropy"] == pytest.approx(0.5)


def test_mac_uses_the_configured_pool_size() -> None:
    """EN: a fresh sub-pool of `pool` points is drawn from the context pools each step.

    CN: 每步从上下文池中新抽 `pool` 个点的子池。
    """
    model = _ToyVelocity(2, seed=9)
    x0 = torch.randn(16, 2, dtype=torch.float64)
    x1 = torch.randn(16, 2, dtype=torch.float64)
    coupling = MACCoupling(reg=0.5, plan="emd", warmup=0, lam=0.0, pool=8)
    batch = coupling.pairs(_context(x0, x1, model=model, seed=10), batch_size=6)
    assert batch.info["pool"] == 8.0
    whole = MACCoupling(reg=0.5, plan="emd", warmup=0, lam=0.0, pool=None)
    whole_batch = whole.pairs(_context(x0, x1, model=model, seed=10), batch_size=6)
    assert whole_batch.info["pool"] == 16.0


def test_mac_warmup_does_not_call_the_model() -> None:
    """EN: before `warmup` the coupling returns independent pairs without a model call.

    CN: 在 `warmup` 之前，耦合返回独立配对，不调用模型。
    """
    x0 = torch.randn(8, 2)
    x1 = torch.randn(8, 2)
    coupling = MACCoupling(reg=0.5, plan="sinkhorn", warmup=5, lam=0.0)
    batch = coupling.pairs(_context(x0, x1, model=_NoCallVelocity(), step=4), batch_size=4)
    assert batch.x0.shape == (4, 2)
    assert batch.x1.shape == (4, 2)
    with pytest.raises(ValueError, match="velocity model"):
        coupling.pairs(_context(x0, x1, model=None, step=5), batch_size=4)


def test_mac_rejects_invalid_knobs() -> None:
    """EN: invalid MAC parameters fail at construction. CN: 非法 MAC 参数在构造时失败。"""
    with pytest.raises(ValueError, match="reg"):
        MACCoupling(reg=0.0)
    with pytest.raises(ValueError, match="solver"):
        MACCoupling(plan=cast(PlanSolver, "hungarian"))
    with pytest.raises(ValueError, match="warmup"):
        MACCoupling(warmup=-1)
    with pytest.raises(ValueError, match="lam"):
        MACCoupling(lam=-0.1)
