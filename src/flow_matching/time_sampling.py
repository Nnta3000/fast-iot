"""Shared time-pair sampling for MeanFlow and two-time drifting.

EN: The paper samples `r` and `t` independently from a marginal (uniform or logit-normal),
sorts them so `t > r`, and sets a fraction to `r = t`. This module is the single implementation
of that rule; trainers only choose a `TimeSamplerConfig`. The legacy conditional-uniform
pairing (`r = t * U`) is retained explicitly for reproducing old runs.

CN: 论文从边际分布（均匀或 logit-normal）独立采样 `r` 与 `t`，排序使 `t > r`，并把一部分设为
`r=t`。本模块是该规则的唯一实现；训练器只选择 `TimeSamplerConfig`。旧的“条件均匀”配对
（`r=t*U`）仅为复现旧运行而保留。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor

from .config import TimeSamplerConfig

__all__ = ["TimePairs", "sample_time_pairs"]


@dataclass(frozen=True)
class TimePairs:
    """One `(r, t)` pair per sample."""

    t: Float[Tensor, " b"]
    r: Float[Tensor, " b"]


def sample_time_pairs(
    count: int,
    *,
    config: TimeSamplerConfig,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> TimePairs:
    """Sample `(r, t)` according to `config`.

    EN: `sorted_independent` draws two independent values from the marginal and assigns the
    larger to `t`; `conditional_uniform` keeps the first as `t` and uses `r = t * U`. A
    fraction `1 - off_diagonal_prob` is set to `r=t`; `corner_prob` then adds exact `(0,1)`
    mass. The result is clamped to `r <= t` and `t >= min_time`.
    CN: `sorted_independent` 从边际独立抽两个值，大者为 `t`；`conditional_uniform` 保留第一个为
    `t`，并令 `r=t*U`。比例 `1-off_diagonal_prob` 设为 `r=t`；随后 `corner_prob` 加入精确
    `(0,1)` 质量。结果裁剪到 `r<=t` 且 `t>=min_time`。
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if config.kind == "uniform":
        first = torch.rand(count, generator=generator, device=device, dtype=dtype)
        second = torch.rand(count, generator=generator, device=device, dtype=dtype)
    else:
        first = torch.sigmoid(
            float(config.logit_mean)
            + float(config.logit_std)
            * torch.randn(count, generator=generator, device=device, dtype=dtype)
        )
        second = torch.sigmoid(
            float(config.logit_mean)
            + float(config.logit_std)
            * torch.randn(count, generator=generator, device=device, dtype=dtype)
        )

    if config.pairing == "sorted_independent":
        t = torch.maximum(first, second)
        r = torch.minimum(first, second)
    else:
        t = first
        r = t * second

    diagonal = (
        torch.rand(count, generator=generator, device=device, dtype=dtype)
        < (1.0 - float(config.off_diagonal_prob))
    )
    r = torch.where(diagonal, t, r)

    if config.corner_prob > 0.0:
        corner = (
            torch.rand(count, generator=generator, device=device, dtype=dtype)
            < float(config.corner_prob)
        )
        t = torch.where(corner, torch.ones_like(t), t)
        r = torch.where(corner, torch.zeros_like(r), r)

    t = t.clamp(min=float(config.min_time), max=1.0)
    r = torch.minimum(r.clamp(min=0.0, max=1.0), t)
    return TimePairs(t=t, r=r)
