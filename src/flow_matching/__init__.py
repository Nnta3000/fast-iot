"""Generative-modelling library: flow matching, drifting and MeanFlow.

CN: 生成式建模库：flow matching、drifting 与 MeanFlow。它不属于 `iot`，也不实现逆 OT。
EN: Reusable components for generative modelling: flow matching (couplings, velocity trainers,
ODE sampling), one-step drifting (kernel field, generator trainer, one forward pass) and one-step
MeanFlow (two-time x/u model, JVP trainer, one forward pass). This is not `iot` and does not
implement inverse OT; the studies compose these pieces.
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
    MeanFlowDriftConfig,
    MeanFlowTrainerConfig,
    TimeSamplerConfig,
    MetricConfig,
    ModelConfig,
    TrainerConfig,
    WeightedCFMTrainerConfig,
)
from .time_sampling import TimePairs, sample_time_pairs
from .contracts import (
    Coupling,
    CouplingContext,
    FeatureExtractor,
    FlowMatchingTrainer,
    Generator,
    Dataset,
    DatasetSpec,
    MeanFlowModel,
    MeanFlowPrediction,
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
    "MeanFlowDriftConfig",
    "MeanFlowModel",
    "MeanFlowPrediction",
    "MeanFlowTrainerConfig",
    "TimeSamplerConfig",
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
    "TimePairs",
    "TrainerConfig",
    "VelocityModel",
    "sample_time_pairs",
    "WeightedCFMTrainerConfig",
]
