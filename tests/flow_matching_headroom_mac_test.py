"""EN: the headroom Section 4 MAC/learned helpers must delegate to `src/flow_matching`.
CN: headroom Section 4 的 MAC/learned helper 必须委托给 `src/flow_matching`。

These tests guard the port that removed the local `x0 - right` sign error and the local
no-grad Sinkhorn. They are study-level: the library tests cover the formulas; these check that
the study wrappers use them.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.studies.flow_matching.headroom.common import mac_error
from experiments.studies.flow_matching.headroom.level0_section4 import (
    DiagCost,
    LinearCost,
    MahalanobisCost,
    RbfCost,
    _mac_error_matrix,
    _mac_error_pairs,
)
from flow_matching.compat import VelocityMLP
from flow_matching.couplings import mac_cost_direct, mac_cost_fast
from flow_matching.couplings.learned import sinkhorn_plan_torch


def test_level0_mac_wrappers_use_the_library() -> None:
    """EN: direct, fast, the Section 4 wrappers and `common.mac_error` agree.
    CN: direct、fast、Section 4 wrapper 与 `common.mac_error` 一致。"""
    torch.manual_seed(0)
    model = VelocityMLP(dim=2, hidden=8).eval()
    x0 = torch.randn(7, 2)
    x1 = torch.randn(7, 2)
    direct = mac_cost_direct(model, x0, x1)
    fast = mac_cost_fast(model, x0, x1)
    assert torch.allclose(direct, fast, atol=1e-10)
    assert torch.allclose(_mac_error_matrix(model, x0, x1), fast, atol=1e-10)
    assert torch.allclose(_mac_error_pairs(model, x0, x1), torch.diagonal(fast), atol=1e-10)
    reference = mac_error(model, x0, x1)
    assert np.allclose(reference, fast.detach().cpu().numpy(), atol=1e-10)


def test_level0_learned_plan_is_differentiable() -> None:
    """EN: the Section 4 learned-cost plan must carry a gradient to the cost network.
    CN: Section 4 learned-cost 计划必须把梯度带到代价网络。"""
    torch.manual_seed(0)
    cost = LinearCost()
    x0 = torch.randn(4, 2)
    x1 = torch.randn(4, 2)
    plan = sinkhorn_plan_torch(cost(x0, x1), reg=0.1, iters=10)
    loss = (plan * torch.randn(4, 4)).sum()
    loss.backward()
    assert cost.a.grad is not None
    assert float(cost.a.grad.abs().sum()) > 0.0


def test_level0_learned_cost_families_start_at_w2_and_move() -> None:
    """EN: diag/Mahalanobis/RBF start at W2 and receive a plan gradient. CN: diag/Mahalanobis/RBF 从 W2 开始且获得计划梯度。"""
    torch.manual_seed(0)
    x0 = torch.randn(5, 2)
    x1 = torch.randn(5, 2)
    base = ((x0[:, None, :] - x1[None, :, :]) ** 2).sum(-1)
    for cost in (DiagCost(), MahalanobisCost(), RbfCost()):
        assert torch.allclose(cost(x0, x1), base, atol=1e-6)
        plan = sinkhorn_plan_torch(cost(x0, x1), reg=0.1, iters=10)
        loss = (plan * torch.randn(5, 5)).sum() + 1e-2 * cost.penalty(x0, x1)
        loss.backward()
        gradients = [parameter.grad for parameter in cost.parameters() if parameter.grad is not None]
        assert gradients
        assert any(float(gradient.abs().sum()) > 0.0 for gradient in gradients)
