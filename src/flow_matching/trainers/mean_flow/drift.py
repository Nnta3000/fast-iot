"""Two-time drifting loss for the MeanFlow trainer.

EN: The flow map `F_theta(z, r, t)` defines a family of generators from `p_t` to `p_r`. This
module scores that family with a kernel drifting field: positives are independent data/noise
draws noised to `r`, negatives are the group's own flow-map outputs, and features are scaled by
the median pairwise distance of the positives. One `(r, t)` is used per group because the field
is a batch statistic. At `(0, 1)` the loss is ordinary drifting.

CN: 流映射 `F_theta(z,r,t)` 定义了从 `p_t` 到 `p_r` 的一族生成器。本模块用核漂移场评估这族生成器：
正样本是独立的数据/噪声配对并按 `r` 加噪，负样本是组内自己的流映射输出，特征按正样本的中位两两
距离缩放。场是批次统计量，因此每组使用一个 `(r,t)`。在 `(0,1)` 处就是普通 drifting。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from ...config import MeanFlowDriftConfig
from ...contracts import MeanFlowModel
from ...models.mean_flow import flow_map
from ..drift import DriftField

__all__ = [
    "DriftDiagnostics",
    "DriftTimes",
    "median_pairwise_scale",
    "sample_drift_times",
    "two_time_drift_loss",
]


@dataclass(frozen=True)
class DriftTimes:
    """One `(r, t)` pair per drift group."""

    t: Float[Tensor, " groups"]
    r: Float[Tensor, " groups"]


@dataclass(frozen=True)
class DriftDiagnostics:
    """Scalar diagnostics returned with the drift loss."""

    drift_norm: float
    scale_mean: float
    valid_fraction: float
    t_mean: float
    r_mean: float


def sample_drift_times(
    count: int,
    *,
    config: MeanFlowDriftConfig,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> DriftTimes:
    """Sample one `(r, t)` per drift group.

    EN: `corner` returns `(0, 1)` for every group. Otherwise `t` is uniform on
    `[max(min_time, min_gap), 1]`, with `corner_prob` mass at `t=1`; for `all`, `r` is uniform
    on `[0, t-min_gap]`, with `r_zero_prob` mass at `r=0`. For `r0`, `r=0` for every group. The
    sampler guarantees `t-r >= min_gap`, so the near-identity region is not used.
    CN: `corner` 对每组返回 `(0,1)`。否则 `t` 在 `[max(min_time,min_gap),1]` 上均匀，并以
    `corner_prob` 的质量取 `t=1`；`all` 时 `r` 在 `[0,t-min_gap]` 上均匀，并以 `r_zero_prob`
    的质量取 `r=0`；`r0` 时每组 `r=0`。采样器保证 `t-r>=min_gap`，因此不使用近恒等区域。
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if config.pair_mode == "corner":
        return DriftTimes(
            t=torch.ones(count, device=device, dtype=dtype),
            r=torch.zeros(count, device=device, dtype=dtype),
        )
    low = max(float(config.min_time), float(config.min_gap))
    t = low + (1.0 - low) * torch.rand(
        count, generator=generator, device=device, dtype=dtype
    )
    if config.corner_prob > 0.0:
        corner = (
            torch.rand(count, generator=generator, device=device, dtype=dtype)
            < float(config.corner_prob)
        )
        t = torch.where(corner, torch.ones_like(t), t)
    else:
        corner = torch.zeros(count, dtype=torch.bool, device=device)
    if config.pair_mode == "r0":
        r = torch.zeros(count, device=device, dtype=dtype)
    else:
        high = (t - float(config.min_gap)).clamp_min(0.0)
        r = high * torch.rand(count, generator=generator, device=device, dtype=dtype)
        if config.r_zero_prob > 0.0:
            zero = (
                torch.rand(count, generator=generator, device=device, dtype=dtype)
                < float(config.r_zero_prob)
            )
            r = torch.where(zero, torch.zeros_like(r), r)
        r = torch.where(corner, torch.zeros_like(r), r)
    return DriftTimes(t=t, r=r)


def median_pairwise_scale(
    positives: Float[Tensor, "groups positives d"],
) -> Float[Tensor, " groups"]:
    """Return the median pairwise distance of each group's positives.

    EN: This is the per-group `p_r` scale used to normalize both the drift features and the
    loss. It is zero only for degenerate positives; the caller clamps it before division.
    CN: 这是每组的 `p_r` 尺度，用于归一化漂移特征与损失。只有退化正样本时为零；调用方在除法前裁剪。
    """
    if positives.ndim != 3:
        raise ValueError(
            f"positives must have shape (groups, positives, d), got {tuple(positives.shape)}"
        )
    if positives.shape[1] < 2:
        raise ValueError(f"positives must contain at least 2 points, got {positives.shape[1]}")
    distances = torch.cdist(positives, positives)
    count = positives.shape[1]
    mask = torch.triu(
        torch.ones((count, count), dtype=torch.bool, device=positives.device),
        diagonal=1,
    )
    values = distances[:, mask]
    if values.shape[1] < 1:
        raise RuntimeError("internal error: no off-diagonal pairwise distances")
    return values.median(dim=1).values.clamp_min(1.0e-8)


def two_time_drift_loss(
    model: MeanFlowModel,
    field: DriftField,
    config: MeanFlowDriftConfig,
    *,
    x: Float[Tensor, "groups group d"],
    epsilon: Float[Tensor, "groups group d"],
    positive_x: Float[Tensor, "groups positives d"],
    positive_epsilon: Float[Tensor, "groups positives d"],
    times: DriftTimes,
    generator: torch.Generator | None = None,
) -> tuple[Float[Tensor, ""], DriftDiagnostics]:
    """Compute the normalized two-time drift loss.

    EN: For each valid group, `y = F_theta(z_t, r, t)`, `pos = (1-r)x' + r epsilon'`, and
    `s = median pairwise distance(pos)`. The loss is the drifting regression in features
    `y/s` and `pos/s`. Positives and the field are stop-gradiented; the gradient flows only
    through `y`. Groups with `t-r < min_gap` are skipped.
    CN: 对每个有效组，`y=F_theta(z_t,r,t)`，`pos=(1-r)x'+r epsilon'`，`s` 为正样本的中位两两距离。
    损失是在 `y/s` 与 `pos/s` 特征空间中的 drifting 回归。正样本与场均 stop-gradient，梯度只通过 `y`
    回传；`t-r<min_gap` 的组跳过。
    """
    if x.ndim != 3 or epsilon.ndim != 3:
        raise ValueError(
            f"x and epsilon must have shape (groups, group, d), got "
            f"{tuple(x.shape)} and {tuple(epsilon.shape)}"
        )
    if x.shape != epsilon.shape:
        raise ValueError(f"x and epsilon must have the same shape, got {tuple(x.shape)} and {tuple(epsilon.shape)}")
    groups, group_size, _ = x.shape
    if group_size != config.group_size:
        raise ValueError(
            f"x has group size {group_size}, expected config.group_size={config.group_size}"
        )
    if positive_x.ndim != 3 or positive_epsilon.ndim != 3:
        raise ValueError(
            "positive_x and positive_epsilon must have shape (groups, positives, d)"
        )
    if positive_x.shape != positive_epsilon.shape:
        raise ValueError("positive_x and positive_epsilon must have the same shape")
    if positive_x.shape[0] != groups:
        raise ValueError(
            f"positive groups {positive_x.shape[0]} do not match x groups {groups}"
        )
    if positive_x.shape[1] != config.positives:
        raise ValueError(
            f"positive count {positive_x.shape[1]} does not match config.positives={config.positives}"
        )
    if times.t.shape != (groups,) or times.r.shape != (groups,):
        raise ValueError(
            f"times must have shape ({groups},), got {tuple(times.t.shape)} and {tuple(times.r.shape)}"
        )

    view_t = times.t[:, None, None]
    view_r = times.r[:, None, None]
    z = (1.0 - view_t) * x + view_t * epsilon
    t_expanded = times.t[:, None].expand(-1, group_size)
    r_expanded = times.r[:, None].expand(-1, group_size)
    y_flat = flow_map(
        model,
        z.reshape(-1, z.shape[-1]),
        r_expanded.reshape(-1),
        t_expanded.reshape(-1),
    )
    y = y_flat.view(groups, group_size, -1)

    positive = (1.0 - view_r) * positive_x + view_r * positive_epsilon
    scale = median_pairwise_scale(positive)
    scale_safe = scale.clamp_min(1.0e-8)
    y_normalized = y / scale_safe[:, None, None]
    positive_normalized = positive / scale_safe[:, None, None]

    gap = times.t - times.r
    valid = gap >= float(config.min_gap)
    valid_indices = torch.nonzero(valid, as_tuple=False).flatten().tolist()
    if not valid_indices:
        return (
            y.sum() * 0.0,
            DriftDiagnostics(
                drift_norm=math.nan,
                scale_mean=math.nan,
                valid_fraction=0.0,
                t_mean=math.nan,
                r_mean=math.nan,
            ),
        )

    losses: list[Tensor] = []
    norms: list[Tensor] = []
    for index in valid_indices:
        current = y_normalized[index]
        positive_group = positive_normalized[index]
        with torch.no_grad():
            drift = field(
                current.detach(),
                positive_group,
                current.detach(),
                generator=generator,
            )
        if drift.shape != current.shape:
            raise RuntimeError(
                f"drift field returned {tuple(drift.shape)}, expected {tuple(current.shape)}"
            )
        target = (current.detach() + drift).detach()
        losses.append((current - target).square().mean())
        norms.append(drift.square().mean().sqrt())

    valid_mask = valid
    diagnostics = DriftDiagnostics(
        drift_norm=float(torch.stack(norms).mean().detach()),
        scale_mean=float(scale[valid_mask].mean().detach()),
        valid_fraction=float(valid.to(dtype=torch.float32).mean()),
        t_mean=float(times.t[valid_mask].mean().detach()),
        r_mean=float(times.r[valid_mask].mean().detach()),
    )
    return torch.stack(losses).mean(), diagnostics
