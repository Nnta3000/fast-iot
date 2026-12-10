"""Shared validation helpers for the metrics area.

CN: metrics 子包的共享校验工具；只接受二维样本矩阵，并统一转换为 float64，使距离定义不依赖调用方 dtype。
EN: Shared validation helpers for the metrics subpackage. Metrics accept 2-D sample matrices
`(n, d)` and evaluate in float64, so a reported distance does not depend on the caller's dtype.
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float

__all__: list[str] = []


def as_sample_matrix(
    samples: Float[np.ndarray, "n d"],
    *,
    name: str,
) -> Float[np.ndarray, "n d"]:
    """Validate one sample matrix and convert it to float64.

    CN: 校验单个样本矩阵并转为 float64；非二维、空、含 NaN/Inf 都立即报错。

    Args:
        samples: candidate `(n, d)` array.
        name: argument name used in error messages.

    Returns:
        The array as a C-contiguous float64 `(n, d)` array.
    """
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D (n, d) array, got shape {array.shape}")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(
            f"{name} must contain at least one point in at least one dimension, "
            f"got shape {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def as_sample_pair(
    generated: Float[np.ndarray, "n d"],
    reference: Float[np.ndarray, "m d"],
    *,
    metric: str,
) -> tuple[Float[np.ndarray, "n d"], Float[np.ndarray, "m d"]]:
    """Validate the two sample matrices a metric receives.

    CN: 校验一个 metric 调用收到的生成样本与参考样本；两条路径的维度必须一致。

    Args:
        generated: generated samples, shape `(n, d)`.
        reference: reference samples, shape `(m, d)`.
        metric: metric name used in error messages.

    Returns:
        Both arrays converted to float64.

    Raises:
        ValueError: if either array is malformed or the point dimensions differ.
    """
    first = as_sample_matrix(generated, name=f"{metric}.generated")
    second = as_sample_matrix(reference, name=f"{metric}.reference")
    if first.shape[1] != second.shape[1]:
        raise ValueError(
            f"{metric} needs matching point dimensions, got {first.shape[1]} and {second.shape[1]}"
        )
    return first, second
