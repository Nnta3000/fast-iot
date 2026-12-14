"""MeanFlow trainer and two-time model utilities.

EN: A one-step flow-based trainer: the model predicts a denoised-image field or average velocity
over a two-time interval, and sampling is one forward pass.
CN: 一步式 flow 训练器：模型在双时间区间上预测去噪图像场或平均速度，采样为一次前向。
"""

from __future__ import annotations

from .drift import (
    DriftDiagnostics,
    DriftTimes,
    median_pairwise_scale,
    sample_drift_times,
    two_time_drift_loss,
)
from .trainer import MeanFlowTrainer, sample_mean_flow_times

__all__ = [
    "DriftDiagnostics",
    "DriftTimes",
    "MeanFlowTrainer",
    "median_pairwise_scale",
    "sample_drift_times",
    "sample_mean_flow_times",
    "two_time_drift_loss",
]
