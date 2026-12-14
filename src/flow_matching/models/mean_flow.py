"""Two-time models for pixel / mean-flow training.

EN: MeanFlow needs a network that maps `(z_t, r, t)` to either a denoised-image field `x` or an
average velocity `u`. This is deliberately separate from `VelocityModel`, which takes one time
and outputs an instantaneous velocity. The first implementation is an MLP for low-dimensional
toys; a pixel DiT can implement the same `MeanFlowModel` protocol later.
CN: MeanFlow 需要把 `(z_t, r, t)` 映射到去噪图像场 `x` 或平均速度 `u` 的网络。它与只接收一个时间、
输出瞬时速度的 `VelocityModel` 明确分开。首个实现是用于低维 toy 的 MLP；像素 DiT 后续实现同一
`MeanFlowModel` 协议。
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import nn

from ..config import ModelConfig
from ..contracts import MeanFlowModel, MeanFlowPrediction
from .mlp import fourier_time_features

__all__ = ["MeanFlowMLP", "build_mean_flow_model", "flow_map"]

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
}


def _activation(name: str) -> nn.Module:
    """Return a fresh activation module for `name`."""
    factory = _ACTIVATIONS.get(name)
    if factory is None:
        raise ValueError(f"unknown activation {name!r}; known: {sorted(_ACTIVATIONS)}")
    return factory()


class MeanFlowMLP(nn.Module):
    """A two-time MLP that outputs `x` or `u`.

    EN: The input is `[z, Fourier(r), Fourier(t), t-r]`; `depth` hidden layers of `hidden`
    units follow, then a linear head of width `dim`. The network is not a velocity field; the
    trainer converts x to u with `(z-x)/t` when `prediction="x"`. The raw `r` and `t` values,
    their Fourier features and the interval `t-r` are all supplied because the (r,t) plane
    matters for the MeanFlow identity.
    CN: 输入为 `[z, Fourier(r), Fourier(t), t-r]`；随后是 `depth` 个 `hidden` 宽隐藏层和一个宽度
    为 `dim` 的线性头。网络不是速度场；当 `prediction="x"` 时训练器用 `(z-x)/t` 转成 u。
    同时提供原始 r、t、傅里叶特征和区间 `t-r`，因为 (r,t) 平面对 MeanFlow 恒等式很重要。
    """

    prediction: MeanFlowPrediction

    def __init__(
        self,
        dim: int,
        config: ModelConfig,
        prediction: MeanFlowPrediction = "x",
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if config.kind != "mlp":
            raise ValueError(f"MeanFlowMLP needs config.kind == 'mlp', got {config.kind!r}")
        if config.time_features < 0:
            raise ValueError(f"time_features must be >= 0, got {config.time_features}")
        if prediction not in ("x", "u"):
            raise ValueError(f"prediction must be 'x' or 'u', got {prediction!r}")
        self.dim = int(dim)
        self.prediction = prediction
        self.time_features = int(config.time_features)
        input_dim = self.dim + 2 * (1 + 2 * self.time_features) + 1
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
        z: Float[torch.Tensor, "b d"],
        r: Float[torch.Tensor, " b"],
        t: Float[torch.Tensor, " b"],
    ) -> Float[torch.Tensor, "b d"]:
        """Return the predicted x or u at `(z, r, t)`."""
        if z.ndim != 2:
            raise ValueError(f"z must have shape (b, dim), got {tuple(z.shape)}")
        if z.shape[1] != self.dim:
            raise ValueError(f"z has last dimension {z.shape[1]}, expected {self.dim}")
        if r.ndim != 1 or t.ndim != 1:
            raise ValueError(
                f"r and t must have shape (b,), got {tuple(r.shape)} and {tuple(t.shape)}"
            )
        if r.shape[0] != z.shape[0] or t.shape[0] != z.shape[0]:
            raise ValueError(
                f"r and t must match z's batch size {z.shape[0]}, got "
                f"{r.shape[0]} and {t.shape[0]}"
            )
        if bool((r > t + 1.0e-6).any()):
            raise ValueError("MeanFlow requires 0 <= r <= t")
        features = torch.cat(
            [
                z,
                fourier_time_features(
                    r, self.time_features, device=z.device, dtype=z.dtype
                ),
                fourier_time_features(
                    t, self.time_features, device=z.device, dtype=z.dtype
                ),
                (t - r)[:, None],
            ],
            dim=1,
        )
        return self.net(features)


def flow_map(
    model: MeanFlowModel,
    z: Float[torch.Tensor, "b d"],
    r: Float[torch.Tensor, " b"],
    t: Float[torch.Tensor, " b"],
) -> Float[torch.Tensor, "b d"]:
    """Evaluate the two-time flow map `F(z, r, t)`.

    EN: For x-prediction, `F = (r/t) z + (1-r/t) x`; for u-prediction,
    `F = z - (t-r) u`. The map satisfies `F(z, t, t) = z` and
    `F(epsilon, 0, 1) = x`. The x branch needs `t > 0` because it divides by `t`.
    CN: x-prediction 时 `F = (r/t) z + (1-r/t) x`；u-prediction 时 `F = z - (t-r) u`。
    该映射满足 `F(z,t,t)=z` 与 `F(epsilon,0,1)=x`。x 分支需要 `t>0`，因为要除以 `t`。
    """
    if z.ndim != 2:
        raise ValueError(f"z must have shape (b, d), got {tuple(z.shape)}")
    if r.ndim != 1 or t.ndim != 1:
        raise ValueError(
            f"r and t must have shape (b,), got {tuple(r.shape)} and {tuple(t.shape)}"
        )
    if r.shape[0] != z.shape[0] or t.shape[0] != z.shape[0]:
        raise ValueError(
            f"r and t must match z's batch size {z.shape[0]}, got "
            f"{r.shape[0]} and {t.shape[0]}"
        )
    if bool((r > t + 1.0e-6).any()):
        raise ValueError("flow_map requires 0 <= r <= t")
    prediction = model.prediction
    if prediction not in ("x", "u"):
        raise ValueError(f"unknown prediction {prediction!r}")
    if prediction == "x" and bool((t <= 0.0).any()):
        raise ValueError("flow_map with prediction='x' requires t > 0")
    output = model(z, r, t)
    if output.shape != z.shape:
        raise RuntimeError(
            f"MeanFlow model returned {tuple(output.shape)}, expected {tuple(z.shape)}"
        )
    if prediction == "x":
        ratio = r / t
        return ratio[:, None] * z + (1.0 - ratio[:, None]) * output
    return z - (t - r)[:, None] * output


def build_mean_flow_model(
    config: ModelConfig,
    *,
    dim: int,
    prediction: MeanFlowPrediction = "x",
) -> MeanFlowMLP:
    """Build a two-time MeanFlow model selected by `config.kind`.

    EN: Only the MLP is implemented in this slice. A pixel DiT should implement the same
    `MeanFlowModel` protocol and be added here without changing the trainer.
    CN: 本切片只实现 MLP。像素 DiT 后续实现同一 `MeanFlowModel` 协议，并在此处添加，不改变训练器。
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if config.kind == "mlp":
        return MeanFlowMLP(dim, config, prediction)
    if config.kind == "dit":
        raise ValueError(
            "the pixel MeanFlow DiT is not implemented yet; use ModelConfig(kind='mlp') "
            "for the low-dimensional implementation"
        )
    raise ValueError(f"unknown model kind {config.kind!r}; known kinds: mlp, dit")
