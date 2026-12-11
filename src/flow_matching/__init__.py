"""Generative-modelling library: flow matching and one-step drifting.

CN: 生成式建模库：flow matching 与一步式 drifting。它不属于 `iot`，也不实现逆 OT。
EN: Reusable components for generative modelling: flow matching (couplings, velocity trainers,
ODE sampling) and one-step drifting (kernel field, generator trainer, one forward pass). This is
not `iot` and does not implement inverse OT; the studies compose these pieces.
"""

from __future__ import annotations

from .config import (
    Arm,
    CFMTrainerConfig,
    CouplingConfig,
    DriftTrainerConfig,
    FieldConfig,
    FlowMatchingTrainerConfig,
    ExperimentSpec,
    GaussianDriftConfig,
    LaplacianDriftConfig,
    LearnedCostTrainerConfig,
    MetricConfig,
    ModelConfig,
    TrainerConfig,
    WeightedCFMTrainerConfig,
)
from .contracts import (
    Coupling,
    CouplingContext,
    FeatureExtractor,
    FlowMatchingTrainer,
    Generator,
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
    "CFMTrainerConfig",
    "DriftTrainerConfig",
    "FieldConfig",
    "FlowMatchingTrainerConfig",
    "GaussianDriftConfig",
    "LaplacianDriftConfig",
    "CouplingConfig",
    "CouplingContext",
    "FeatureExtractor",
    "FlowMatchingTrainer",
    "Generator",
    "Dataset",
    "DatasetSpec",
    "ExperimentSpec",
    "Metric",
    "LearnedCostTrainerConfig",
    "MetricConfig",
    "ModelConfig",
    "PairBatch",
    "TrainResult",
    "TrainStats",
    "Trainer",
    "TrainerConfig",
    "VelocityModel",
    "WeightedCFMTrainerConfig",
]
