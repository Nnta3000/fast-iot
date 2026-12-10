"""Trainers: CFM, weighted CFM and learned-cost flow matching.

EN: Every trainer owns its model(s), optimiser(s) and EMA, consumes a `Coupling`, reports
`TrainStats` through hooks and never writes files. `build_trainer` is the only factory the
experiment layer needs; arms are config values, not subclasses.

CN: 每个训练器拥有模型、优化器与 EMA，消费 `Coupling`，通过钩子上报 `TrainStats`，且不写文件。
`build_trainer` 是实验层需要的唯一工厂；臂是配置值，不是子类。
"""

from __future__ import annotations


from torch import nn

from ..config import CFMTrainerConfig, LearnedCostTrainerConfig, TrainerConfig, WeightedCFMTrainerConfig
from ..contracts import Trainer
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
from .cfm import CFMTrainer
from .learned_cost import LearnedCostTrainer
from ..couplings.learned import sinkhorn_plan_torch
from .weighted import WeightedCFMTrainer

__all__ = [
    "CHECKPOINT_NAME",
    "CFMTrainer",
    "CheckpointState",
    "EMA",
    "LearnedCostTrainer",
    "WeightedCFMTrainer",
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
    config: TrainerConfig,
    model: nn.Module,
    *,
    device: str = "auto",
    cost_model: nn.Module | None = None,
) -> Trainer:
    """Build the trainer named by `config.kind`.

    EN: `learned_cost` needs an injected cost network `cost_model(x0, x1) -> (b, b)` because the
    contracts have no field for it in `CouplingContext`; every other kind rejects a cost model.
    The returned object satisfies `contracts.Trainer`.

    CN: `learned_cost` 需要注入代价网络 `cost_model(x0, x1) -> (b, b)`，因为契约的
    `CouplingContext` 没有该字段；其余类型拒绝代价模型。返回值满足 `contracts.Trainer`。
    """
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
        "use CFMTrainerConfig, WeightedCFMTrainerConfig or LearnedCostTrainerConfig"
    )
