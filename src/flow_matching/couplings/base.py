"""Shared machinery for coupling implementations.

EN: Shared machinery for coupling implementations: pool validation, pair assembly, squared
distances, plan diagnostics and device resolution. Nothing here samples pairs (that is
`sampling.py`) and nothing here defines a particular coupling.
CN: 耦合实现的共享机械：池校验、配对装配、平方距离、计划诊断和设备解析。这里不实现采样，
采样在 `sampling.py`；也不实现任何具体耦合。
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch
from jaxtyping import Float, Int

from ..contracts import CouplingContext, PairBatch, VelocityModel


def resolve_device(device: str) -> torch.device:
    """EN: turn `"auto"` into CUDA when it is available, otherwise CPU; other strings pass through.

    CN: 把 `"auto"` 解析为可用的 CUDA（否则 CPU）；其他字符串直接交给 `torch.device`。
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def check_pools(context: CouplingContext) -> tuple[int, int, int]:
    """EN: validate the context pools and return `(n_source, n_target, dim)`.

    CN: 校验上下文中的两个池，返回 `(源点数, 目标点数, 维度)`。
    """
    x0_pool = context.x0_pool
    x1_pool = context.x1_pool
    if x0_pool.ndim != 2 or x1_pool.ndim != 2:
        raise ValueError(
            "coupling pools must be 2-D `(points, dim)` tensors, got "
            f"{tuple(x0_pool.shape)} and {tuple(x1_pool.shape)}"
        )
    if x0_pool.shape[0] < 1 or x1_pool.shape[0] < 1:
        raise ValueError("coupling pools must contain at least one point")
    if x0_pool.shape[1] != x1_pool.shape[1]:
        raise ValueError(
            f"source and target pools must share a dimension, got {x0_pool.shape[1]} and {x1_pool.shape[1]}"
        )
    if x0_pool.device != x1_pool.device:
        raise ValueError(
            f"source and target pools must share a device, got {x0_pool.device} and {x1_pool.device}"
        )
    return int(x0_pool.shape[0]), int(x1_pool.shape[0]), int(x0_pool.shape[1])


def require_batch_size(batch_size: int, *, available: int, what: str) -> None:
    """EN: fail early when a batch asks for more pairs than the named source can provide.

    CN: 当批次请求的配对数超过指定来源可提供数量时尽早报错。
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if batch_size > available:
        raise ValueError(f"batch_size {batch_size} exceeds the {what} size {available}")


def require_model(context: CouplingContext) -> VelocityModel:
    """EN: return the context model or fail with the reason a model-aligned coupling needs one.

    CN: 返回上下文中的模型；缺失时给出模型对齐耦合需要它的原因。
    """
    if context.model is None:
        raise ValueError("this coupling needs a velocity model in the coupling context")
    return context.model


def squared_euclidean(
    a: Float[torch.Tensor, "m d"],
    b: Float[torch.Tensor, "n d"],
) -> Float[torch.Tensor, "m n"]:
    """EN: squared Euclidean distances in float64 through the Gram identity.

    One matmul plus two norm terms, so the cost matrix costs `O(m n d)`; the result is clamped at
    zero to absorb float64 cancellation on near-identical points. Used by the fast MAC path (two
    calls: one per endpoint residual) and by every W2/OT coupling.

    CN: 用 Gram 恒等式在 float64 下计算平方欧氏距离：一次矩阵乘加两个范数项，代价 `O(m n d)`。结果截断到
    非负以吸收近似重合点的 float64 消去误差。快速 MAC 路径（每个端点残差调用一次）与所有 W2/OT 耦合都使用它。
    """
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"points must be 2-D, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"point dimensions differ: {a.shape[1]} and {b.shape[1]}")
    left = a.detach().double()
    right = b.detach().double()
    distances = (
        (left * left).sum(dim=1)[:, None]
        + (right * right).sum(dim=1)[None, :]
        - 2.0 * (left @ right.T)
    )
    return distances.clamp_min_(0.0)


def take_rows(
    pool: Float[torch.Tensor, "n d"],
    rows: Int[np.ndarray, "count"],
) -> Float[torch.Tensor, "count d"]:
    """EN: gather rows by NumPy indices, keeping the pool's device and dtype.

    CN: 按 NumPy 下标取行，保持池的设备与 dtype。
    """
    if pool.ndim != 2:
        raise ValueError(f"a row pool must be 2-D, got shape {tuple(pool.shape)}")
    if rows.size < 1:
        raise ValueError("at least one row index is required")
    if int(rows.min()) < 0 or int(rows.max()) >= pool.shape[0]:
        raise ValueError(f"row indices must lie in [0, {pool.shape[0]})")
    index = torch.as_tensor(rows, dtype=torch.long, device=pool.device)
    return pool.index_select(0, index)


def gather_pairs(
    *,
    x0_pool: Float[torch.Tensor, "n0 d"],
    x1_pool: Float[torch.Tensor, "n1 d"],
    rows: Int[np.ndarray, "b"],
    columns: Int[np.ndarray, "b"],
    device: torch.device,
    detach: bool,
    info: Mapping[str, float] | None = None,
) -> PairBatch:
    """EN: assemble a `PairBatch` from pre-sampled indices; `detach=True` makes the result stop-grad.

    CN: 由已采样的下标装配 `PairBatch`；`detach=True` 使结果为 stop-grad。
    """
    if rows.shape != columns.shape:
        raise ValueError(f"rows and columns must match, got {rows.shape} and {columns.shape}")
    if rows.size < 1:
        raise ValueError("a pair batch needs at least one pair")
    x0 = take_rows(x0_pool, rows)
    x1 = take_rows(x1_pool, columns)
    if detach:
        x0 = x0.detach()
        x1 = x1.detach()
    return PairBatch(x0=x0.to(device), x1=x1.to(device), info=dict(info or {}))


def plan_entropy(plan: Float[np.ndarray, "m n"]) -> float:
    """EN: normalised Shannon entropy of a plan rescaled to a probability matrix, in `[0, 1]`.

    CN: 计划按总质量归一为概率矩阵后的归一化 Shannon 熵，取值 `[0, 1]`。
    """
    total = float(plan.sum())
    if total <= 0.0:
        raise ValueError("cannot compute the entropy of a plan with no mass")
    probabilities = np.asarray(plan, dtype=np.float64) / total
    positive = probabilities > 0.0
    entropy = -float((probabilities[positive] * np.log(probabilities[positive])).sum())
    normaliser = float(np.log(plan.size)) if plan.size > 1 else 1.0
    return entropy / normaliser if normaliser > 0.0 else 0.0
