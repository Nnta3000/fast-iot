"""The drifting field used by one-step drifting generators.

EN: This is the kernel/softmax construction of Deng et al., *Generative Modeling via Drifting*
(2026), Algorithm 2. The field is computed on feature vectors, not on model parameters; it is
zero when the positive and negative feature sets coincide (without the self mask). The trainer
uses one field per feature (scale/location) and sums the losses.
CN: Deng et al. 2026《Generative Modeling via Drifting》Algorithm 2 的核/softmax 构造。漂移场在特征向量上
计算；当正负特征集合相同（不启用 self mask）时为零。训练器对每个特征（尺度/位置）计算一个场并求和。
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import Tensor

__all__ = ["compute_drift", "compute_drift_multi"]


def _check_matrix(value: Tensor, *, name: str) -> Tensor:
    if value.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {tuple(value.shape)}")
    if value.shape[0] < 1 or value.shape[1] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {tuple(value.shape)}")
    return value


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
