"""Trainers: flow-matching CFM variants and the one-step drifting trainer.

EN: The factory returns the general `contracts.Trainer` protocol. Flow-matching trainers are
coupling-based and sample by ODE integration; `DriftTrainer` is one-step and has no coupling.
CN: 工厂返回通用 `contracts.Trainer`。flow-matching 训练器基于 coupling 并积分 ODE；
`DriftTrainer` 是一步式且没有 coupling。
"""

from __future__ import annotations

from torch import nn

from ..config import (
    CFMTrainerConfig,
    DriftTrainerConfig,
    FlowMatchingTrainerConfig,
    LearnedCostTrainerConfig,
    WeightedCFMTrainerConfig,
)
from ..contracts import Trainer
from ..couplings.learned import sinkhorn_plan_torch
from .base import (
    CHECKPOINT_NAME,
    EMA,
    CheckpointState,
    cfm_loss,
    cfm_target,
    load_checkpoint,
    resolve_device,
    sample_flow,
    save_checkpoint,
)
from .drift import (
    DriftField,
    DriftTrainer,
    GaussianDriftField,
    LaplacianDriftField,
    SumDriftField,
    build_drift_field,
)
from .flow_matching import CFMTrainer, LearnedCostTrainer, WeightedCFMTrainer

__all__ = [
    "CHECKPOINT_NAME",
    "CFMTrainer",
    "CheckpointState",
    "DriftField",
    "DriftTrainer",
    "EMA",
    "GaussianDriftField",
    "LaplacianDriftField",
    "LearnedCostTrainer",
    "SumDriftField",
    "WeightedCFMTrainer",
    "build_drift_field",
    "build_trainer",
    "cfm_loss",
    "cfm_target",
    "load_checkpoint",
    "resolve_device",
    "sample_flow",
    "save_checkpoint",
    "sinkhorn_plan_torch",
]


def build_trainer(
    config: FlowMatchingTrainerConfig | DriftTrainerConfig,
    model: nn.Module,
    *,
    device: str = "auto",
    cost_model: nn.Module | None = None,
) -> Trainer:
    """Build the trainer named by `config.kind`.

    EN: `learned_cost` needs an injected cost network `cost_model(x0, x1) -> (b, b)`; the
    other flow-matching kinds reject it, and `drift` rejects it too. The returned object
    satisfies the general `contracts.Trainer`; only flow-matching objects additionally satisfy
    the semantic `FlowMatchingTrainer` marker.
    CN: `learned_cost` 需要注入代价网络 `cost_model(x0, x1) -> (b, b)`；其他 flow-matching 类型与
    `drift` 都拒绝它。返回对象满足通用 `contracts.Trainer`；只有 flow-matching 对象额外满足语义
    标记 `FlowMatchingTrainer`。
    """
    if isinstance(config, DriftTrainerConfig):
        if cost_model is not None:
            raise ValueError("a cost_model is only used by the learned_cost trainer")
        return DriftTrainer(model, config, device=device)
    if isinstance(config, LearnedCostTrainerConfig):
        if cost_model is None:
            raise ValueError(
                "the learned_cost trainer needs an injected cost model: "
                "build_trainer(..., cost_model=...)"
            )
        return LearnedCostTrainer(model, cost_model, config, device=device)
    if isinstance(config, WeightedCFMTrainerConfig):
        if cost_model is not None:
            raise ValueError("a cost_model is only used by the learned_cost trainer")
        return WeightedCFMTrainer(model, config, device=device)
    if isinstance(config, CFMTrainerConfig):
        if cost_model is not None:
            raise ValueError("a cost_model is only used by the learned_cost trainer")
        return CFMTrainer(model, config, device=device)
    raise TypeError(
        f"unsupported trainer config {type(config).__name__}; "
        "use CFMTrainerConfig, WeightedCFMTrainerConfig, LearnedCostTrainerConfig or "
        "DriftTrainerConfig"
    )
