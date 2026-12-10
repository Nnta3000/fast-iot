"""Learned-cost CFM trainer: a cost network induces a differentiable OT plan.

EN: This trainer owns two models and two optimisers. The injected cost network
`cost_model(x0, x1)` returns a `(b, b)` matrix; `sinkhorn_plan_torch` turns it into a doubly stochastic
plan with uniform marginals **without detaching**, so the plan carries gradients back to the cost
network. The velocity model trains on the plan's `argmax` pairs with the CFM loss; the cost
network trains so that its plan puts mass on pairs whose endpoints the EMA velocity already
aligns (the MAC endpoint cost). Both objectives are evaluated every step.

CN: 该训练器拥有两个模型与两个优化器。注入的代价网络 `cost_model(x0, x1)` 返回 `(b, b)` 矩阵；
`sinkhorn_plan_torch` 在不 detach 的情况下把它变成均匀边际的双随机计划，因此计划对代价网络可微。
速度模型在计划的 `argmax` 配对上用 CFM 损失训练；代价网络则使计划把质量放在 EMA 速度的端点
已经对齐的配对上（MAC 端点代价）。两个目标每步都计算。

Contract note / 契约说明:
    `contracts.py` has no cost-network field in `CouplingContext`, so the cost model is injected
    into this trainer and the `Coupling` supplies only candidate pairs. When a cost-conditioned
    coupling interface exists, it should replace the internal re-pairing, not the trainer's
    optimisers. This deviation is deliberate and reported to the parent; `contracts.py` was not
    edited.
    `contracts.py` 的 `CouplingContext` 没有代价网络字段，因此代价模型注入本训练器，`Coupling`
    只提供候选配对。未来若有代价条件耦合接口，应替换内部的重新配对，而不是训练器的优化器。
"""

from __future__ import annotations

from typing import Mapping, cast

import torch
from jaxtyping import Float
from torch import nn

from ..config import TrainerConfig
from ..contracts import PairBatch
from ..couplings.learned import sinkhorn_plan_torch
from .base import cfm_loss, cfm_target, finite_or_nan, module_dtype, total_grad_norm
from .cfm import CFMTrainer, _StepOutcome


def _squared_distances(
    first: Float[torch.Tensor, "b d"],
    second: Float[torch.Tensor, "b d"],
) -> Float[torch.Tensor, "b b"]:
    """Squared Euclidean distances between flattened rows, via the Gram identity.

    CN: 展平行之间的平方欧氏距离，用 Gram 恒等式。
    """
    a = first.flatten(start_dim=1)
    b = second.flatten(start_dim=1)
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"feature sizes differ: {a.shape[1]} and {b.shape[1]}")
    return ((a * a).sum(dim=1)[:, None] + (b * b).sum(dim=1)[None, :] - 2.0 * a @ b.T).clamp_min(0.0)


@torch.no_grad()
def _endpoint_alignment_cost(
    model: nn.Module,
    x0: Float[torch.Tensor, "b d"],
    x1: Float[torch.Tensor, "b d"],
) -> Float[torch.Tensor, "b b"]:
    """Model-aligned endpoint cost averaged over `t in {0, 1}` (the MAC cost).

    EN: `0.5 * (||(v(x0, 0) + x0) - x1||^2 + ||x0 + (v(x1, 1) - x1)||^2)`. It is detached: the
    cost network is the only model that receives a gradient from this term.

    CN: `0.5 * (||(v(x0,0)+x0) - x1||^2 + ||x0 + (v(x1,1)-x1)||^2)`。该值被 detach：本项只对
    代价网络产生梯度。
    """
    batch = x0.shape[0]
    zeros = torch.zeros(batch, device=x0.device, dtype=x0.dtype)
    ones = torch.ones(batch, device=x0.device, dtype=x0.dtype)
    left = model(x0, zeros) + x0
    right = model(x1, ones) - x1
    return 0.5 * (_squared_distances(left, x1) + _squared_distances(x0, -right))


class LearnedCostTrainer(CFMTrainer):
    """CFM trainer with a learned ground cost and a differentiable plan.

    EN: The `coupling` passed to `fit` selects the candidate pairs for a step (for example an
    independent coupling). The cost network then re-pairs those candidates with a differentiable
    Sinkhorn plan. The velocity optimiser uses `config.lr`; the cost optimiser uses
    `config.cost_lr`. `sinkhorn_reg`, `sinkhorn_iters` and `cost_weight` are trainer-level knobs
    because `TrainerConfig` does not define them.

    CN: `fit` 的 `coupling` 只负责为一歩挑选候选配对（例如独立耦合）；代价网络再用可微 Sinkhorn
    计划在这些候选上重新配对。速度优化器用 `config.lr`，代价优化器用 `config.cost_lr`。
    `sinkhorn_reg`、`sinkhorn_iters` 与 `cost_weight` 是训练器级参数，因为 `TrainerConfig` 未定义。
    """

    def __init__(
        self,
        model: nn.Module,
        cost_model: nn.Module,
        config: TrainerConfig,
        *,
        device: str = "auto",
        sinkhorn_reg: float = 0.1,
        sinkhorn_iters: int = 40,
        cost_weight: float = 1.0,
    ) -> None:
        super().__init__(model, config, device=device)
        if not isinstance(cost_model, nn.Module):
            raise TypeError(f"cost_model must be a torch.nn.Module, got {type(cost_model).__name__}")
        if not any(True for _ in cost_model.parameters()):
            raise ValueError("cost_model must have at least one parameter")
        if sinkhorn_reg <= 0:
            raise ValueError(f"sinkhorn_reg must be > 0, got {sinkhorn_reg}")
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {sinkhorn_iters}")
        if cost_weight <= 0:
            raise ValueError(f"cost_weight must be > 0, got {cost_weight}")
        self.cost_model: nn.Module = cost_model
        self.cost_model.to(self.device)
        self.cost_optimiser = torch.optim.Adam(self.cost_model.parameters(), lr=config.cost_lr)
        self.sinkhorn_reg = float(sinkhorn_reg)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.cost_weight = float(cost_weight)

    def _train_step(
        self,
        batch: PairBatch,
        *,
        generator: torch.Generator,
    ) -> _StepOutcome:
        """One velocity step and one cost step.

        EN: The plan is computed once, before the velocity update. The velocity loss sees only
        the hard `argmax` pairing (the plan is detached for that path); the cost loss keeps the
        plan attached and backpropagates through it.

        CN: 计划在速度更新之前计算一次。速度损失只用硬 `argmax` 配对（该路径对计划 detach）；
        代价损失保留计划的梯度并反传穿过它。
        """
        x0, x1, weights = self._prepare_batch(batch)
        dtype = module_dtype(self.model)
        if x0.shape[0] < 2:
            raise ValueError("learned-cost training needs at least two candidate pairs per step")
        cost = self.cost_model(x0, x1)
        if cost.shape != (x0.shape[0], x1.shape[0]):
            raise ValueError(
                f"cost_model must return ({x0.shape[0]}, {x1.shape[0]}), got {tuple(cost.shape)}"
            )
        if not cost.is_floating_point():
            raise ValueError("cost_model must return a floating-point matrix")
        plan = sinkhorn_plan_torch(cost, reg=self.sinkhorn_reg, iters=self.sinkhorn_iters)
        plan_error = float((plan.sum(dim=1) - 1.0 / plan.shape[0]).detach().abs().sum())
        with torch.no_grad():
            columns = plan.argmax(dim=1)
            x1_paired = x1[columns]
        t = torch.rand((x0.shape[0],), generator=generator, device=self.device, dtype=dtype)
        x_t, target = cfm_target(x0, x1_paired, t)
        prediction = self.model(x_t, t)
        velocity_loss = cfm_loss(prediction, target, weights=weights)
        self.optimiser.zero_grad(set_to_none=True)
        velocity_loss.backward()
        velocity_grad = total_grad_norm(self.model)
        self.optimiser.step()

        self.cost_optimiser.zero_grad(set_to_none=True)
        with torch.no_grad():
            alignment = _endpoint_alignment_cost(self.ema.model, x0, x1)
        cost_loss = (plan * alignment).sum() * self.cost_weight
        cost_loss.backward()
        cost_grad = total_grad_norm(self.cost_model)
        self.cost_optimiser.step()

        top1 = float(plan.detach().max(dim=1).values.mean()) * float(x0.shape[0])
        extra = {
            "velocity_loss": finite_or_nan(velocity_loss.detach()),
            "cost_loss": finite_or_nan(cost_loss.detach()),
            "cost_grad_norm": cost_grad,
            "plan_error": plan_error,
            "plan_top1": top1,
            "batch": float(x0.shape[0]),
        }
        extra.update({str(key): float(value) for key, value in batch.info.items()})
        return _StepOutcome(
            loss=finite_or_nan(velocity_loss.detach()),
            grad_norm=velocity_grad,
            extra=extra,
        )

    def _payload(self) -> dict[str, object]:
        """Checkpoint extras: the learned cost network and its optimiser."""
        payload = super()._payload()
        payload["cost_model"] = self.cost_model.state_dict()
        payload["cost_optimiser"] = self.cost_optimiser.state_dict()
        return payload

    def _restore_payload(self, payload: Mapping[str, object]) -> None:
        """Restore the learned cost network and its optimiser."""
        super()._restore_payload(payload)
        cost_state = payload.get("cost_model")
        optimiser_state = payload.get("cost_optimiser")
        if not isinstance(cost_state, Mapping) or not isinstance(optimiser_state, Mapping):
            raise ValueError("learned-cost checkpoint is missing the cost network or its optimiser")
        self.cost_model.load_state_dict(cast(Mapping[str, torch.Tensor], cost_state))
        self.cost_optimiser.load_state_dict(cast(dict[str, object], optimiser_state))
