"""Multilayer-perceptron velocity field with Fourier time features.

EN: The MLP is the default model for low-dimensional flow-matching problems. It concatenates
the state `x` with a deterministic time encoding and maps the result through `depth` hidden
layers. The time encoding matches the one used by the existing `flow_matching` study:
`[t, sin(2*pi*k*t), cos(2*pi*k*t)]` for `k = 1 .. time_features`.
CN: MLP 是低维 flow matching 的默认模型：把状态 `x` 与确定性的时间编码拼接后送入 `depth`
    个隐藏层。时间编码与既有 `flow_matching` 研究一致：
    对 `k = 1 .. time_features` 取 `[t, sin(2*pi*k*t), cos(2*pi*k*t)]`。
"""

from __future__ import annotations

import math

import torch
from jaxtyping import Float
from torch import nn

from ..config import ModelConfig

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
}


def _activation(name: str) -> nn.Module:
    """Return a fresh activation module for `name`.

    EN: The lookup is explicit so an unknown name fails early with a clear message instead of
    silently falling back to the default activation.
    CN: 显式查表；未知名字尽早报错，而不是静默回退到默认激活函数。
    """
    factory = _ACTIVATIONS.get(name)
    if factory is None:
        known = ", ".join(sorted(_ACTIVATIONS))
        raise ValueError(f"unknown activation {name!r}; known activations: {known}")
    return factory()


def fourier_time_features(
    t: Float[torch.Tensor, " b"],
    count: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Float[torch.Tensor, "b features"]:
    """Encode times with the study's Fourier features.

    EN: Returns `[t, sin(2*pi*1*t), ..., sin(2*pi*count*t), cos(2*pi*1*t), ...,
    cos(2*pi*count*t)]`, shape `(b, 1 + 2*count)`. `count = 0` returns only `t`.
    CN: 返回 `[t, sin(2*pi*1*t), ..., sin(2*pi*count*t), cos(2*pi*1*t), ...,
    cos(2*pi*count*t)]`，形状 `(b, 1 + 2*count)`；`count = 0` 时只返回 `t`。
    """
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if device is None:
        device = t.device
    if dtype is None:
        dtype = t.dtype
    values = t.to(device=device, dtype=dtype)
    column = values[:, None]
    if count == 0:
        return column
    frequencies = 2.0 * math.pi * torch.arange(1, count + 1, device=device, dtype=dtype)
    phases = column * frequencies[None, :]
    return torch.cat([column, torch.sin(phases), torch.cos(phases)], dim=1)


class VelocityMLP(nn.Module):
    """A time-conditioned MLP velocity field `v(x, t)`.

    EN: The input is `[x, time_features(t)]`; `depth` counts hidden layers of `hidden` units,
    so `depth = 2` reproduces the two-hidden-layer model of the existing study. The output has
    the same shape as `x`. `t` must be one-dimensional `(b,)`, as required by
    `contracts.VelocityModel`.
    CN: 输入为 `[x, time_features(t)]`；`depth` 是 `hidden` 宽隐藏层的数量，因此 `depth = 2`
    复现既有研究的两隐藏层模型。输出与 `x` 同形。按 `contracts.VelocityModel` 的要求，`t`
    必须是一维 `(b,)`。
    """

    def __init__(self, dim: int, config: ModelConfig) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if config.kind != "mlp":
            raise ValueError(f"VelocityMLP needs config.kind == 'mlp', got {config.kind!r}")
        if config.time_features < 0:
            raise ValueError(f"time_features must be >= 0, got {config.time_features}")
        self.dim = int(dim)
        self.time_features = int(config.time_features)
        input_dim = self.dim + 1 + 2 * self.time_features
        layers: list[nn.Module] = [
            nn.Linear(input_dim, config.hidden),
            _activation(config.activation),
        ]
        for _ in range(config.depth - 1):
            layers.append(nn.Linear(config.hidden, config.hidden))
            layers.append(_activation(config.activation))
        layers.append(nn.Linear(config.hidden, self.dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        x: Float[torch.Tensor, "b d"],
        t: Float[torch.Tensor, " b"],
    ) -> Float[torch.Tensor, "b d"]:
        """Return the velocity at `(x, t)`.

        EN: `t` is broadcast over the batch and encoded with `self.time_features` frequencies;
        the encoding follows `x`'s device and dtype so the model also runs in float64 or on a
        GPU.
        CN: `t` 按批广播，并用 `self.time_features` 个频率编码；编码跟随 `x` 的设备与 dtype，
        因此模型也能在 float64 或 GPU 上运行。
        """
        if x.ndim != 2:
            raise ValueError(f"x must have shape (b, dim), got {tuple(x.shape)}")
        if x.shape[1] != self.dim:
            raise ValueError(f"x has last dimension {x.shape[1]}, expected {self.dim}")
        if t.ndim != 1:
            raise ValueError(f"t must have shape (b,), got {tuple(t.shape)}")
        if t.shape[0] != x.shape[0]:
            raise ValueError(
                f"t has batch size {t.shape[0]}, expected {x.shape[0]} to match x"
            )
        features = fourier_time_features(
            t, self.time_features, device=x.device, dtype=x.dtype
        )
        return self.net(torch.cat([x, features], dim=1))
