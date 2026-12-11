"""Feature extractors for the drifting loss.

EN: The training objective is applied in a feature space. The first package slice exposes the
identity extractor so the algorithm can be tested end to end; a pretrained multi-scale encoder
can implement the same protocol later without changing `DriftTrainer`.
CN: 训练目标作用在特征空间。首个包内版本提供恒等提取器以端到端测试算法；预训练多尺度编码器后续实现
同一协议，不改变 `DriftTrainer`。
"""

from __future__ import annotations

from typing import Sequence

from jaxtyping import Float
from torch import nn, Tensor

__all__ = ["IdentityFeatures", "build_feature_extractor"]


class IdentityFeatures(nn.Module):
    """Return the input as one feature tensor."""

    def forward(self, x: Float[Tensor, "b d"]) -> Sequence[Float[Tensor, "b d"]]:
        """EN: identity feature map. CN: 恒等特征映射。"""
        return (x,)


def build_feature_extractor(kind: str) -> nn.Module:
    """Build the feature extractor selected by `kind`.

    EN: Only `identity` is implemented in this package slice; unknown names fail loudly rather
    than silently falling back to raw space.
    CN: 本包内只实现 `identity`；未知名称直接报错，不静默回退到原始空间。
    """
    if kind == "identity":
        return IdentityFeatures()
    raise ValueError(f"unknown feature_kind {kind!r}; known: ['identity']")
