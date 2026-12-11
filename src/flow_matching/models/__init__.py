"""Velocity models for flow matching and generator adapters for drifting.

EN: Both models satisfy `contracts.VelocityModel`: `forward(x, t)` takes `x` of shape
`(b, d)` and `t` of shape `(b,)`, and returns a velocity of shape `(b, d)`. `build_model`
dispatches on `config.kind`, so an experiment arm selects a model with configuration data,
not a new class.
CN: 两个模型都满足 `contracts.VelocityModel`：`forward(x, t)` 接收形状 `(b, d)` 的 `x` 与
    形状 `(b,)` 的 `t`，返回形状 `(b, d)` 的速度。`build_model` 按 `config.kind` 分发，
    因此实验臂用配置数据选择模型，而不是新建类。
"""

from __future__ import annotations

from ..config import ModelConfig
from .dit import DiT
from .generator import GeneratorDiT, GeneratorMLP, build_generator
from .mlp import VelocityMLP

__all__ = ["DiT", "GeneratorDiT", "GeneratorMLP", "ModelConfig", "VelocityMLP", "build_generator", "build_model"]


def build_model(config: ModelConfig, *, dim: int) -> VelocityMLP | DiT:
    """Build the velocity model selected by `config.kind`.

    EN: `dim` is the flat data dimension. The MLP accepts any positive `dim`; the DiT requires
    `dim == 3 * image_size^2`, because it reshapes flat images internally. Both returned
    objects satisfy `contracts.VelocityModel`.
    CN: `dim` 是展平后的数据维度。MLP 接受任意正整数 `dim`；DiT 要求
    `dim == 3 * image_size^2`，因为它在内部 reshape 展平图像。两个返回值都满足
    `contracts.VelocityModel`。
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if config.kind == "mlp":
        return VelocityMLP(dim, config)
    if config.kind == "dit":
        expected = 3 * config.image_size**2
        if dim != expected:
            raise ValueError(
                f"dit needs dim == 3 * image_size^2 == {expected}, got {dim}"
            )
        return DiT(config)
    raise ValueError(f"unknown model kind {config.kind!r}; known kinds: mlp, dit")
