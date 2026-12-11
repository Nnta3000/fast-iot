"""Drifting trainer and field utilities.

EN: A one-step, non-flow generative trainer: the generator is trained by a kernel drifting
field, not by a velocity/ODE objective. `DriftTrainer.sample` is one forward pass.
CN: 一步式、非 flow 的生成训练器：用核漂移场训练生成器，而不是速度/ODE 目标。
`DriftTrainer.sample` 是一次前向。
"""

from __future__ import annotations

from .features import IdentityFeatures, build_feature_extractor
from .field import (
    DriftField,
    GaussianDriftField,
    LaplacianDriftField,
    SumDriftField,
    build_drift_field,
    compute_drift,
    compute_drift_multi,
    compute_laplacian_separate,
    compute_score_drift,
)
from .trainer import DriftTrainer

__all__ = [
    "DriftField",
    "DriftTrainer",
    "GaussianDriftField",
    "IdentityFeatures",
    "LaplacianDriftField",
    "SumDriftField",
    "build_drift_field",
    "build_feature_extractor",
    "compute_drift",
    "compute_drift_multi",
    "compute_laplacian_separate",
    "compute_score_drift",
]
