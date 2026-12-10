"""Flow-matching library: datasets, models, couplings, trainers and metrics.

CN: 生成式 flow matching 的可复用组件。它不属于 `iot`，也不实现逆 OT。
EN: Reusable components for generative flow matching. This is not `iot` and does not implement
inverse OT; the studies compose these pieces.
"""

from __future__ import annotations

from .config import (
    Arm,
    CouplingConfig,
    ExperimentSpec,
    MetricConfig,
    ModelConfig,
    TrainerConfig,
)
from .contracts import (
    Coupling,
    CouplingContext,
    Dataset,
    DatasetSpec,
    Metric,
    PairBatch,
    Trainer,
    TrainResult,
    TrainStats,
    VelocityModel,
)

__all__ = [
    "Arm",
    "Coupling",
    "CouplingConfig",
    "CouplingContext",
    "Dataset",
    "DatasetSpec",
    "ExperimentSpec",
    "Metric",
    "MetricConfig",
    "ModelConfig",
    "PairBatch",
    "TrainResult",
    "TrainStats",
    "Trainer",
    "TrainerConfig",
    "VelocityModel",
]
