"""Trainers: CFM variants, drifting and MeanFlow.

EN: The factory returns the general `contracts.Trainer` protocol. CFM trainers are
coupling-based and sample by ODE integration; `DriftTrainer` and `MeanFlowTrainer` are one-step
and do not consume a coupling. MeanFlow trains a two-time model with a JVP objective.
CN: 工厂返回通用 `contracts.Trainer`。CFM 训练器基于 coupling 并积分 ODE；`DriftTrainer` 与
`MeanFlowTrainer` 是一步式且不消费 coupling。MeanFlow 用 JVP 目标训练两时间模型。
"""

from __future__ import annotations

from torch import nn

from ..config import (
    CFMTrainerConfig,
    DriftTrainerConfig,
    FlowMatchingTrainerConfig,
    LearnedCostTrainerConfig,
    MeanFlowTrainerConfig,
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
from .mean_flow import MeanFlowTrainer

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
    "MeanFlowTrainer",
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
    config: FlowMatchingTrainerConfig | DriftTrainerConfig | MeanFlowTrainerConfig,
    model: nn.Module,
    *,
    device: str = "auto",
    cost_model: nn.Module | None = None,
) -> Trainer:
    """Build the trainer named by `config.kind`.

    EN: `learned_cost` needs an injected cost network `cost_model(x0, x1) -> (b, b)`; the
    other flow-matching kinds reject it, and `drift`/`mean_flow` reject it too. The returned
    object satisfies the general `contracts.Trainer`; only the CFM variants additionally
    satisfy the semantic `FlowMatchingTrainer` marker.
    CN: `learned_cost` 需要注入代价网络 `cost_model(x0, x1) -> (b, b)`；其他 flow-matching 类型与
    `drift`/`mean_flow` 都拒绝它。返回对象满足通用 `contracts.Trainer`；只有 CFM 变体额外满足语义
    标记 `FlowMatchingTrainer`。
    """
    if isinstance(config, MeanFlowTrainerConfig):
        if cost_model is not None:
            raise ValueError("a cost_model is only used by the learned_cost trainer")
        return MeanFlowTrainer(model, config, device=device)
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
        "use CFMTrainerConfig, WeightedCFMTrainerConfig, LearnedCostTrainerConfig, "
        "DriftTrainerConfig or MeanFlowTrainerConfig"
    )
