"""Metrics and model diagnostics for flow-matching experiments.

CN: 指标注册表：`MetricConfig` 的 `kind` 映射到具体类；配置不可知的部分（设备、权重）用默认值，实验层可自行替换。
EN: Metric registry: map `MetricConfig.kind` to a concrete class. Configuration that is not part of
`MetricConfig` (device, weight paths) uses defaults and can be replaced by the experiment layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

from ..config import MetricConfig
from ..contracts import Metric
from .fid import FID, FeatureStatistics, FrechetDistance, frechet_distance
from .pixel import PixelFID, RBFMMD
from .straightness import Straightness
from .w2 import EXACT_W2_MAX_POINTS, EnergyDistance, ExactW2, SlicedW2

# EN: `Straightness` is a model diagnostic rather than a pure `Metric`; the union makes the
# deviation explicit at the registry boundary.
# CN: `Straightness` 是模型诊断而非纯 `Metric`；联合类型在注册表边界显式标出这一偏离。
MetricLike: TypeAlias = Metric | Straightness

__all__ = [
    "EXACT_W2_MAX_POINTS",
    "FID",
    "EnergyDistance",
    "ExactW2",
    "FeatureStatistics",
    "FrechetDistance",
    "MetricLike",
    "PixelFID",
    "RBFMMD",
    "SlicedW2",
    "Straightness",
    "build_metric",
    "build_metrics",
    "frechet_distance",
]


def build_metric(config: MetricConfig) -> MetricLike:
    """Instantiate the metric named by `config.kind`.

    CN: 按 `config.kind` 实例化指标。

    Args:
        config: one metric arm.

    Returns:
        A `Metric`, except for `"straightness"`, which returns the model diagnostic.

    Raises:
        ValueError: if `kind` is not registered, or `exact_size` exceeds the exact-W2 cap.
    """
    if config.kind == "sliced_w2":
        return SlicedW2(projections=config.projections, seed=config.seed)
    if config.kind == "energy":
        return EnergyDistance()
    if config.kind == "exact_w2":
        return ExactW2(max_points=config.exact_size)
    if config.kind == "straightness":
        return Straightness(seed=config.seed)
    if config.kind == "fid":
        return FID()
    known = "sliced_w2, energy, exact_w2, straightness, fid"
    raise ValueError(f"unknown metric kind {config.kind!r}; known kinds: {known}")


def build_metrics(configs: Sequence[MetricConfig]) -> tuple[MetricLike, ...]:
    """Instantiate a sequence of metric arms in order.

    CN: 按顺序实例化一组指标配置。

    Args:
        configs: metric arms from one `Arm`.

    Returns:
        The metrics in the same order as `configs`.

    Raises:
        ValueError: if two arms resolve to the same metric name (records are keyed by name).
    """
    metrics = tuple(build_metric(config) for config in configs)
    names = [metric.name for metric in metrics]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"metric names must be unique, got duplicates {duplicates}")
    return metrics
