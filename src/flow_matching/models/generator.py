"""Generator models for one-step (non-flow) trainers.

EN: The flow-matching models are time-conditioned velocity fields. A drifting generator is a
plain map `epsilon -> x`, so this module provides a thin adapter that calls the same network
body with a fixed zero time. The adapter is deliberately separate from `VelocityModel`: new
generator architectures can be added without changing the flow-matching models.
CN: flow matching 模型是带时间条件的速度场；drifting 生成器是普通的 `epsilon -> x` 映射。本模块用固定
零时间调用同一个网络主体，并提供独立的生成器接口，避免把速度模型误当成生成器。
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import nn

from ..config import ModelConfig
from .dit import DiT
from .mlp import VelocityMLP

__all__ = ["GeneratorDiT", "GeneratorMLP", "build_generator"]


class GeneratorMLP(nn.Module):
    """One-step MLP generator over the library's MLP body.

    EN: The body is the same width/depth MLP; `t = 0` is a fixed dummy input because the
    architecture is time-conditioned. It is not a velocity field in this role.
    CN: 主体沿用同宽/深的 MLP；由于架构带时间条件，`t=0` 是固定占位输入；此处它不是速度场。
    """

    def __init__(self, dim: int, config: ModelConfig) -> None:
        super().__init__()
        if config.kind != "mlp":
            raise ValueError(f"GeneratorMLP needs config.kind == 'mlp', got {config.kind!r}")
        self.dim = int(dim)
        self.inner = VelocityMLP(self.dim, config)

    def forward(self, epsilon: Float[torch.Tensor, "b d"]) -> Float[torch.Tensor, "b d"]:
        """Map noise to a generated sample."""
        if epsilon.ndim != 2 or epsilon.shape[1] != self.dim:
            raise ValueError(
                f"epsilon must have shape (b, {self.dim}), got {tuple(epsilon.shape)}"
            )
        time = torch.zeros(epsilon.shape[0], device=epsilon.device, dtype=epsilon.dtype)
        return self.inner(epsilon, time)


class GeneratorDiT(nn.Module):
    """One-step DiT generator over flattened RGB images.

    EN: `DiT` already maps a flat image-shaped input to the same shape; with a fixed zero time
    it is a valid image generator. The noise input has the image shape, so the same `dim`
    validation as `build_model` applies.
    CN: `DiT` 已把展平图像形状映射到同形输出；固定零时间后即可作为图像生成器。噪声输入与图像同形，
    因此沿用 `build_model` 的 `dim` 校验。
    """

    def __init__(self, dim: int, config: ModelConfig) -> None:
        super().__init__()
        expected = 3 * int(config.image_size) ** 2
        if int(dim) != expected:
            raise ValueError(f"GeneratorDiT needs dim == 3 * image_size^2 == {expected}, got {dim}")
        self.dim = int(dim)
        self.inner = DiT(config)

    def forward(self, epsilon: Float[torch.Tensor, "b d"]) -> Float[torch.Tensor, "b d"]:
        """Map noise to a generated image."""
        if epsilon.ndim != 2 or epsilon.shape[1] != self.dim:
            raise ValueError(
                f"epsilon must have shape (b, {self.dim}), got {tuple(epsilon.shape)}"
            )
        time = torch.zeros(epsilon.shape[0], device=epsilon.device, dtype=epsilon.dtype)
        return self.inner(epsilon, time)


def build_generator(config: ModelConfig, *, dim: int) -> nn.Module:
    """Build a one-step generator selected by `config.kind`.

    EN: This is the generator counterpart of `models.build_model`; it does not make the model
    a velocity field. The returned module is a valid `contracts.Generator`.
    CN: 这是 `models.build_model` 的生成器对应物；不会把模型标成速度场。返回模块满足
    `contracts.Generator`。
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if config.kind == "mlp":
        return GeneratorMLP(dim, config)
    if config.kind == "dit":
        return GeneratorDiT(dim, config)
    raise ValueError(f"unknown generator kind {config.kind!r}; known kinds: mlp, dit")
