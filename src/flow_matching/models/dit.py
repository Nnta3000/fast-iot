"""A small diffusion transformer (DiT) velocity field for flat images.

EN: This is a dependency-light port of the DiT used by the CIFAR-10 study
(`experiments/studies/flow_matching_headroom/cifar.py`): patch embedding with a strided
convolution, fixed sinusoidal time embedding, adaLN-modulated transformer blocks and a linear
patch head. The only change is the interface: the public model consumes and returns flat
tensors `(b, 3 * image_size^2)`, as required by `contracts.VelocityModel`, and reshapes
internally.
CN: 这是 CIFAR-10 研究（`experiments/studies/flow_matching_headroom/cifar.py`）所用 DiT 的
    轻量移植：步长卷积的图像块嵌入、固定正弦时间嵌入、adaLN 调制的 Transformer 块和线性
    图像块输出头。唯一改动是接口：按 `contracts.VelocityModel`，公开模型接收并返回展平张量
    `(b, 3 * image_size^2)`，并在内部 reshape。
"""

from __future__ import annotations

import math

import torch
from jaxtyping import Float
from torch import nn

from ..config import ModelConfig

_CHANNELS = 3
_HEADS = 4


def _sinusoidal_time_embedding(
    t: Float[torch.Tensor, " b"],
    dim: int,
) -> Float[torch.Tensor, "b dim"]:
    """Return the fixed sinusoidal embedding of `t` with width `dim`.

    EN: Uses the transformer convention `10000^{-k/half}`; odd widths are obtained by
    truncating the usual even-width embedding to `dim` columns.
    CN: 采用 Transformer 惯例 `10000^{-k/half}`；奇数宽度由常见的偶数宽嵌入截断到 `dim` 列。
    """
    half = (dim + 1) // 2
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / half
    )
    arguments = t[:, None] * frequencies[None, :]
    embedding = torch.cat([torch.cos(arguments), torch.sin(arguments)], dim=1)
    return embedding[:, :dim]


class _DiTBlock(nn.Module):
    """One pre-norm transformer block with adaLN modulation.

    EN: Self-attention and an MLP branch, each scaled and shifted by a per-sample condition;
    the modulation layer is zero-initialised so every block starts as the identity.
    CN: 自注意力与 MLP 两个分支，各自按样本条件缩放、平移；调制层零初始化，使每个块初始为
    恒等映射。
    """

    def __init__(self, dim: int, heads: int, mlp: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Linear(mlp, dim))
        self.modulation = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(
        self,
        tokens: Float[torch.Tensor, "b tokens dim"],
        condition: Float[torch.Tensor, "b dim"],
    ) -> Float[torch.Tensor, "b tokens dim"]:
        """Return the updated token sequence."""
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(
            condition
        ).chunk(6, dim=1)
        hidden = self.norm1(tokens) * (1.0 + scale1[:, None]) + shift1[:, None]
        hidden = self.attn(hidden, hidden, hidden, need_weights=False)[0]
        tokens = tokens + gate1[:, None] * hidden
        hidden = self.norm2(tokens) * (1.0 + scale2[:, None]) + shift2[:, None]
        return tokens + gate2[:, None] * self.mlp(hidden)


class DiT(nn.Module):
    """A small unconditional DiT velocity field over flattened RGB images.

    EN: Configuration mapping (see `config.ModelConfig`): `base_channels` is the token width,
    `blocks` is the number of transformer blocks, `patch` is the patch side and `image_size`
    is the square image side. `hidden` and `depth` are MLP fields and are ignored here. The
    forward signature follows `contracts.VelocityModel`: `x` is `(b, 3 * image_size^2)` and
    `t` is `(b,)`.
    CN: 配置映射（见 `config.ModelConfig`）：`base_channels` 是 token 宽度，`blocks` 是
    Transformer 块数，`patch` 是图像块边长，`image_size` 是方形图像边长；`hidden` 与
    `depth` 是 MLP 字段，此处忽略。前向签名遵循 `contracts.VelocityModel`：
    `x` 为 `(b, 3 * image_size^2)`，`t` 为 `(b,)`。
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.kind != "dit":
            raise ValueError(f"DiT needs config.kind == 'dit', got {config.kind!r}")
        if config.blocks < 1:
            raise ValueError(f"blocks must be >= 1, got {config.blocks}")
        if config.base_channels < _HEADS or config.base_channels % _HEADS != 0:
            raise ValueError(
                f"base_channels must be a positive multiple of {_HEADS}, "
                f"got {config.base_channels}"
            )
        if config.image_size % config.patch != 0:
            raise ValueError(
                f"image_size ({config.image_size}) must be divisible by "
                f"patch ({config.patch})"
            )
        self.image_size = int(config.image_size)
        self.patch = int(config.patch)
        self.channels = _CHANNELS
        self.dim = int(config.base_channels)
        self.side = self.image_size // self.patch
        self.flat_dim = self.channels * self.image_size**2
        self.embed = nn.Conv2d(self.channels, self.dim, self.patch, self.patch)
        self.position = nn.Parameter(torch.zeros(1, self.side**2, self.dim))
        self.time = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )
        self.blocks = nn.ModuleList(
            [_DiTBlock(self.dim, _HEADS, 4 * self.dim) for _ in range(int(config.blocks))]
        )
        self.norm = nn.LayerNorm(self.dim, elementwise_affine=False)
        self.modulation = nn.Linear(self.dim, 2 * self.dim)
        self.head = nn.Linear(self.dim, self.patch**2 * self.channels)

    def forward(
        self,
        x: Float[torch.Tensor, "b d"],
        t: Float[torch.Tensor, " b"],
    ) -> Float[torch.Tensor, "b d"]:
        """Return the velocity at `(x, t)`.

        EN: `x` is reshaped to `(b, 3, image_size, image_size)` for the convolutional patch
        embedding and flattened back after the linear patch head, so callers see the same
        `(b, d)` layout as every other `VelocityModel`.
        CN: `x` 先 reshape 为 `(b, 3, image_size, image_size)` 供卷积图像块嵌入使用，经过线性
        图像块输出头后再展平，因此调用方看到的布局与其他 `VelocityModel` 一样是 `(b, d)`。
        """
        if x.ndim != 2:
            raise ValueError(f"x must have shape (b, d), got {tuple(x.shape)}")
        if x.shape[1] != self.flat_dim:
            raise ValueError(
                f"x has last dimension {x.shape[1]}, expected {self.flat_dim} = "
                f"{self.channels} * {self.image_size}^2"
            )
        if t.ndim != 1:
            raise ValueError(f"t must have shape (b,), got {tuple(t.shape)}")
        if t.shape[0] != x.shape[0]:
            raise ValueError(
                f"t has batch size {t.shape[0]}, expected {x.shape[0]} to match x"
            )
        batch = x.shape[0]
        tokens = self.embed(x.reshape(batch, self.channels, self.image_size, self.image_size))
        tokens = tokens.flatten(2).transpose(1, 2) + self.position
        condition = self.time(
            _sinusoidal_time_embedding(t.to(device=x.device, dtype=x.dtype), self.dim)
        )
        for block in self.blocks:
            tokens = block(tokens, condition)
        shift, scale = self.modulation(condition).chunk(2, dim=1)
        tokens = self.norm(tokens) * (1.0 + scale[:, None]) + shift[:, None]
        patches = self.head(tokens)
        images = patches.reshape(
            batch, self.side, self.side, self.patch, self.patch, self.channels
        ).permute(0, 5, 1, 3, 2, 4)
        return images.reshape(batch, self.flat_dim)
