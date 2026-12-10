"""EN: regression test that the CIFAR learned-cost plan is differentiable.
CN: CIFAR learned-cost 计划可微性的回归测试。

`cifar._sinkhorn_log` is `@torch.no_grad`; using it in the learned battery left every cost at its identity
initialisation (`plan_drift == 0`). The local `_sinkhorn_grad` must pass a gradient from the plan to the cost.
"""

from __future__ import annotations

import torch

from experiments.studies.flow_matching_headroom.cifar_learned import DiagCost, _sinkhorn_grad


def test_learned_cost_gets_a_plan_gradient() -> None:
    """EN: the plan-weighted loss must produce a nonzero cost gradient. CN: 计划加权损失必须给代价非零梯度。"""
    torch.manual_seed(0)
    cost = DiagCost(dimension=8)
    x0 = torch.randn(4, 8)
    x1 = torch.randn(4, 8)
    plan, _, _ = _sinkhorn_grad(cost(x0, x1), 0.1, 20)
    loss = (plan * torch.randn(4, 4)).sum()
    loss.backward()
    assert cost.log_weights.grad is not None
    assert float(cost.log_weights.grad.abs().sum()) > 0.0
