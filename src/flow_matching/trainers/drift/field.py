"""The drifting field used by one-step drifting generators.

EN: This is the kernel/softmax construction of Deng et al., *Generative Modeling via Drifting*
(2026), Algorithm 2. The field is computed on feature vectors, not on model parameters; it is
zero when the positive and negative feature sets coincide (without the self mask). The trainer
uses one field per feature (scale/location) and sums the losses. `LaplacianDriftField` is the
joint or separate Laplacian kernel field; `GaussianDriftField` is the separate-softmax Gaussian
score field, optionally evaluated at a noised point.
CN: Deng et al. 2026《Generative Modeling via Drifting》Algorithm 2 的核/softmax 构造。漂移场在特征向量上
计算；当正负特征集合相同（不启用 self mask）时为零。训练器对每个特征（尺度/位置）计算一个场并求和。
`LaplacianDriftField` 是联合或分离的 Laplacian 核场；`GaussianDriftField` 是分离 softmax 的高斯
分数场，可在加噪点求值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from jaxtyping import Float
from torch import Tensor

from ...config import (
    DriftNormalization,
    FieldConfig,
    GaussianDriftConfig,
    LaplacianDriftConfig,
)

__all__ = [
    "DriftField",
    "GaussianDriftField",
    "LaplacianDriftField",
    "SumDriftField",
    "build_drift_field",
    "compute_drift",
    "compute_drift_multi",
    "compute_laplacian_separate",
    "compute_score_drift",
]


def _check_matrix(value: Tensor, *, name: str) -> Tensor:
    if value.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {tuple(value.shape)}")
    if value.shape[0] < 1 or value.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(value.shape)}")
    return value


@runtime_checkable
class DriftField(Protocol):
    """A drift field `V(x, y_pos, y_neg)`.

    EN: The field owns its kernel and estimator parameters. `generator` is used only by fields
    that evaluate a score at a noised point; deterministic fields ignore it.
    CN: 场拥有自己的核与估计参数。只有需要在加噪点求分数的场使用 `generator`；确定性场忽略它。
    """

    def __call__(
        self,
        x: Float[Tensor, "batch features"],
        y_pos: Float[Tensor, "pos features"],
        y_neg: Float[Tensor, "neg features"],
        *,
        generator: torch.Generator | None = None,
    ) -> Float[Tensor, "batch features"]:
        ...


@dataclass(frozen=True)
class LaplacianDriftField:
    """Laplacian kernel drift field.

    EN: `normalization="joint"` is Algorithm 2: one joint softmax over positives and negatives
    plus row/column normalization. `normalization="separate"` is the population mean-shift form
    with one softmax per side. `temperature` is the Laplacian kernel scale.
    CN: `normalization="joint"` 是 Algorithm 2：正负联合 softmax 与行/列归一化；
    `normalization="separate"` 是每侧独立 softmax 的均值漂移形式。`temperature` 是 Laplacian 核尺度。
    """

    temperature: float
    normalization: DriftNormalization = "joint"
    ignore_self: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
            raise TypeError(f"temperature must be a number, got {self.temperature!r}")
        if float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.normalization not in ("joint", "separate"):
            raise ValueError(
                f"normalization must be 'joint' or 'separate', got {self.normalization!r}"
            )
        if not isinstance(self.ignore_self, bool):
            raise TypeError(f"ignore_self must be a bool, got {self.ignore_self!r}")

    def __call__(
        self,
        x: Float[Tensor, "batch features"],
        y_pos: Float[Tensor, "pos features"],
        y_neg: Float[Tensor, "neg features"],
        *,
        generator: torch.Generator | None = None,
    ) -> Float[Tensor, "batch features"]:
        """EN: evaluate the Laplacian field. CN: 计算 Laplacian 场。"""
        if self.normalization == "joint":
            return compute_drift(
                x,
                y_pos,
                y_neg,
                temperature=float(self.temperature),
                ignore_self=self.ignore_self,
            )
        return compute_laplacian_separate(
            x,
            y_pos,
            y_neg,
            temperature=float(self.temperature),
            ignore_self=self.ignore_self,
        )


@dataclass(frozen=True)
class GaussianDriftField:
    """Gaussian score field, evaluated at `x` or at `z = x + sigma * epsilon`.

    EN: Both variants use the Gaussian kernel, separate positive/negative softmaxes, same-batch
    negatives and diagonal removal. `noised=False` is the clean mean-shift / score difference at
    `x`; `noised=True` is the score at the noised point, i.e. the KL-smoothed field. The field
    returns `sigma^2` times the score difference.
    CN: 两个变体都使用高斯核、分离的正负 softmax、同批负样本与对角线去除。`noised=False` 是 `x`
    处的干净均值漂移/分数差；`noised=True` 是在加噪点处的分数，即 KL 平滑场。场返回 `sigma^2`
    乘分数差。
    """

    sigma: float
    noised: bool = False
    ignore_self: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.sigma, bool) or not isinstance(self.sigma, (int, float)):
            raise TypeError(f"sigma must be a number, got {self.sigma!r}")
        if float(self.sigma) <= 0.0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        if not isinstance(self.noised, bool):
            raise TypeError(f"noised must be a bool, got {self.noised!r}")
        if not isinstance(self.ignore_self, bool):
            raise TypeError(f"ignore_self must be a bool, got {self.ignore_self!r}")

    def __call__(
        self,
        x: Float[Tensor, "batch features"],
        y_pos: Float[Tensor, "pos features"],
        y_neg: Float[Tensor, "neg features"],
        *,
        generator: torch.Generator | None = None,
    ) -> Float[Tensor, "batch features"]:
        """EN: evaluate the Gaussian score field. CN: 计算高斯分数场。"""
        z = x
        if self.noised:
            if generator is None:
                raise ValueError(
                    "GaussianDriftField(noised=True) needs a torch.Generator to draw z"
                )
            z = x + float(self.sigma) * torch.randn(
                x.shape, generator=generator, device=x.device, dtype=x.dtype
            )
        return compute_score_drift(
            z,
            y_pos,
            y_neg,
            temperature=float(self.sigma),
            ignore_self=self.ignore_self,
        )


@dataclass(frozen=True)
class SumDriftField:
    """Sum several drift fields at the same feature scale.

    EN: Used for multi-temperature Laplacian configs; the paper aggregates fields by summation.
    CN: 用于多温度 Laplacian 配置；论文通过求和聚合多个场。
    """

    fields: tuple[DriftField, ...]

    def __post_init__(self) -> None:
        if not self.fields:
            raise ValueError("SumDriftField needs at least one field")

    def __call__(
        self,
        x: Float[Tensor, "batch features"],
        y_pos: Float[Tensor, "pos features"],
        y_neg: Float[Tensor, "neg features"],
        *,
        generator: torch.Generator | None = None,
    ) -> Float[Tensor, "batch features"]:
        """EN: sum the member fields. CN: 对成员场求和。"""
        total = self.fields[0](x, y_pos, y_neg, generator=generator)
        for field in self.fields[1:]:
            total = total + field(x, y_pos, y_neg, generator=generator)
        return total


def build_drift_field(config: FieldConfig) -> DriftField:
    """Build the field object selected by a frozen `FieldConfig`.

    EN: The factory is the only place that maps config to class. `LaplacianDriftConfig` with
    several temperatures becomes a `SumDriftField`; the one-temperature case is the field itself.
    CN: 工厂是配置到类的唯一映射处。多温度的 `LaplacianDriftConfig` 变成 `SumDriftField`；
    单温度时直接返回该场。
    """
    if isinstance(config, LaplacianDriftConfig):
        fields = tuple(
            LaplacianDriftField(
                temperature=float(temperature),
                normalization=config.normalization,
            )
            for temperature in config.temperatures
        )
        if len(fields) == 1:
            return fields[0]
        return SumDriftField(fields)
    if isinstance(config, GaussianDriftConfig):
        return GaussianDriftField(sigma=float(config.sigma), noised=config.noised)
    raise TypeError(f"cannot build a drift field from {type(config).__name__}")


def compute_drift(
    x: Float[Tensor, "batch features"],
    y_pos: Float[Tensor, "pos features"],
    y_neg: Float[Tensor, "neg features"],
    *,
    temperature: float,
    ignore_self: bool = False,
) -> Float[Tensor, "batch features"]:
    """Return the drifting vector `V(x, y_pos, y_neg)` for one feature.

    EN: The logits are `-||x-y|| / temperature`; a softmax is taken over the concatenated
    positive/negative axis and over the batch axis, then the two normalisations are combined
    geometrically. `ignore_self=True` applies the paper's large diagonal penalty when `y_neg`
    is the generated batch itself (same shape as `x`).
    CN: logits 为 `-||x-y||/temperature`；在拼接的正/负样本轴和 batch 轴上各做一次 softmax，再几何
    组合。`ignore_self=True` 在 `y_neg` 就是生成批次（与 `x` 同形）时施加论文的对角惩罚。
    """
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    x = _check_matrix(x, name="x")
    y_pos = _check_matrix(y_pos, name="y_pos")
    y_neg = _check_matrix(y_neg, name="y_neg")
    if x.shape[1] != y_pos.shape[1] or x.shape[1] != y_neg.shape[1]:
        raise ValueError(
            "x, y_pos and y_neg must share the feature dimension; got "
            f"{tuple(x.shape)}, {tuple(y_pos.shape)}, {tuple(y_neg.shape)}"
        )
    if ignore_self:
        if y_neg.shape != x.shape:
            raise ValueError(
                "ignore_self requires y_neg to have the same shape as x, got "
                f"{tuple(y_neg.shape)} and {tuple(x.shape)}"
            )

    dist_pos = torch.cdist(x, y_pos)
    dist_neg = torch.cdist(x, y_neg)
    if ignore_self:
        size = int(x.shape[0])
        dist_neg = dist_neg + torch.eye(size, device=x.device, dtype=x.dtype) * 1.0e6

    logits = torch.cat([-dist_pos / float(temperature), -dist_neg / float(temperature)], dim=1)
    row = torch.softmax(logits, dim=1)
    column = torch.softmax(logits, dim=0)
    weights = torch.sqrt(row * column)
    weight_pos, weight_neg = weights.split([y_pos.shape[0], y_neg.shape[0]], dim=1)

    # EN: Eq. (11): the y+ term is weighted by the total negative mass and vice versa.
    # CN: 式 (11)：y+ 项乘以负样本总权重，反之亦然。
    drift_pos = (weight_pos * weight_neg.sum(dim=1, keepdim=True)) @ y_pos
    drift_neg = (weight_neg * weight_pos.sum(dim=1, keepdim=True)) @ y_neg
    return drift_pos - drift_neg


def compute_laplacian_separate(
    x: Float[Tensor, "batch features"],
    y_pos: Float[Tensor, "pos features"],
    y_neg: Float[Tensor, "neg features"],
    *,
    temperature: float,
    ignore_self: bool = False,
) -> Float[Tensor, "batch features"]:
    """Return the Laplacian mean-shift field with separate side normalizers.

    EN: This is the population form of the paper's attraction/repulsion field:
    one softmax over the positives, one over the negatives, and the difference of the two
    kernel-weighted means. The `-x` terms cancel. It is not the joint row/column estimator of
    Algorithm 2; that one is `compute_drift`.
    CN: 这是论文吸引/排斥场的总体形式：正样本一个 softmax、负样本一个 softmax，再取两个核加权均值之差。
    `-x` 项相消。它不是 Algorithm 2 的联合行/列估计器；后者是 `compute_drift`。
    """
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    x = _check_matrix(x, name="x")
    y_pos = _check_matrix(y_pos, name="y_pos")
    y_neg = _check_matrix(y_neg, name="y_neg")
    if x.shape[1] != y_pos.shape[1] or x.shape[1] != y_neg.shape[1]:
        raise ValueError(
            "x, y_pos and y_neg must share the feature dimension; got "
            f"{tuple(x.shape)}, {tuple(y_pos.shape)}, {tuple(y_neg.shape)}"
        )
    if ignore_self and y_neg.shape != x.shape:
        raise ValueError(
            "ignore_self requires y_neg to have the same shape as x, got "
            f"{tuple(y_neg.shape)} and {tuple(x.shape)}"
        )

    dist_pos = torch.cdist(x, y_pos)
    dist_neg = torch.cdist(x, y_neg)
    if ignore_self:
        dist_neg = dist_neg.clone()
        dist_neg.fill_diagonal_(float("inf"))
    weights_pos = torch.softmax(-dist_pos / float(temperature), dim=1)
    weights_neg = torch.softmax(-dist_neg / float(temperature), dim=1)
    return weights_pos @ y_pos - weights_neg @ y_neg


def compute_drift_multi(
    x: Float[Tensor, "batch features"],
    y_pos: Float[Tensor, "pos features"],
    y_neg: Float[Tensor, "neg features"],
    *,
    temperatures: tuple[float, ...],
    ignore_self: bool = False,
) -> Float[Tensor, "batch features"]:
    """Sum the drift over several kernel temperatures.

    EN: The paper aggregates multiple temperatures by summing the normalized fields. This
    function performs the unnormalized sum; normalization belongs to the feature/drift wrapper
    once a real encoder is added.
    CN: 论文对多个温度下的归一化场求和；这里先做未归一化求和，真实编码器加入后再做特征/漂移归一化。
    """
    if not temperatures:
        raise ValueError("temperatures must be non-empty")
    total: Tensor | None = None
    for temperature in temperatures:
        value = compute_drift(
            x, y_pos, y_neg, temperature=float(temperature), ignore_self=ignore_self
        )
        total = value if total is None else total + value
    assert total is not None
    return total


def compute_score_drift(
    z: Float[Tensor, "batch features"],
    y_pos: Float[Tensor, "pos features"],
    y_neg: Float[Tensor, "neg features"],
    *,
    temperature: float,
    ignore_self: bool = False,
) -> Float[Tensor, "batch features"]:
    """Return the Gaussian score-difference field evaluated at `z`.

    EN: This is the separate-softmax kernel estimate of
    `sigma^2 * (score p_sigma(z) - score q_sigma(z))`:
    each side has its own softmax over the kernel values, and the returned vector is the
    difference of the two kernel-weighted means. The `-z` terms cancel, so the result is
    `sigma^2` times the score difference, not `sigma^2` times a mean position. The caller
    decides whether `z` is the clean `x` or a noised point `x + sigma * epsilon`; this function
    only evaluates the field, which keeps the two variants identical apart from `z`.

    `ignore_self=True` removes the diagonal when `y_neg` is the same generated batch as `z`:
    the other negatives are independent, so dropping the matching particle is enough. The
    diagonal is filled with `+inf` before the negative softmax, not with a finite penalty.

    CN: 这是分离 softmax 的核估计，目标是 `sigma^2 * (score p_sigma(z) - score q_sigma(z))`。
    正、负两侧各自做 softmax，返回两个核加权均值之差；`-z` 项相消，因此结果是 `sigma^2` 乘分数差，
    而不是 `sigma^2` 乘均值位置。调用方决定 `z` 是干净 `x` 还是加噪点 `x + sigma * epsilon`；
    本函数只负责在 `z` 上求场。`ignore_self=True` 在 `y_neg` 与 `z` 同一生成批次时去掉对角线；
    其余负样本相互独立，去掉对应粒子即可。对角线在对负 softmax 前置为 `+inf`，不是有限惩罚。
    """
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    z = _check_matrix(z, name="z")
    y_pos = _check_matrix(y_pos, name="y_pos")
    y_neg = _check_matrix(y_neg, name="y_neg")
    if z.shape[1] != y_pos.shape[1] or z.shape[1] != y_neg.shape[1]:
        raise ValueError(
            "z, y_pos and y_neg must share the feature dimension; got "
            f"{tuple(z.shape)}, {tuple(y_pos.shape)}, {tuple(y_neg.shape)}"
        )
    if ignore_self and y_neg.shape != z.shape:
        raise ValueError(
            "ignore_self requires y_neg to have the same shape as z, got "
            f"{tuple(y_neg.shape)} and {tuple(z.shape)}"
        )

    bandwidth = float(temperature)
    dist_pos = torch.cdist(z, y_pos)
    dist_neg = torch.cdist(z, y_neg)
    if ignore_self:
        dist_neg = dist_neg.clone()
        dist_neg.fill_diagonal_(float("inf"))
    weights_pos = torch.softmax(-dist_pos.square() / (2.0 * bandwidth**2), dim=1)
    weights_neg = torch.softmax(-dist_neg.square() / (2.0 * bandwidth**2), dim=1)
    return weights_pos @ y_pos - weights_neg @ y_neg
