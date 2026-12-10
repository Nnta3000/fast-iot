"""Transitional adapters for the pre-library flow-matching studies.

EN: The studies were written before `src/flow_matching` existed. This module keeps their public
names (`VelocityMLP(dim, hidden)`, `_sliced_w2`, `_rollout`, ...) while delegating to the library
model, metrics and sampler. It is a migration seam, not a second implementation: delete it after
the study drivers are rewritten to the `ExperimentSpec` API.
CN: 研究代码早于 `src/flow_matching`。本模块保留旧公开名，但委托给库中的模型、指标与采样器；它是迁移接缝，
不是第二套实现。研究驱动改写到 `ExperimentSpec` 后应删除。
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Float
from torch import nn

from .config import ModelConfig
from .metrics import EnergyDistance, ExactW2, SlicedW2
from .models import VelocityMLP as _VelocityMLP

__all__ = [
    "DEFAULT_BATCH",
    "DEFAULT_LR",
    "EVAL_POINTS",
    "VelocityMLP",
    "energy",
    "mode_metrics",
    "rollout",
    "sliced_w2",
    "wasserstein2",
]

EVAL_POINTS = 4096
DEFAULT_BATCH = 256
DEFAULT_LR = 1.0e-3


class VelocityMLP(nn.Module):
    """Old `VelocityMLP(dim, hidden)` signature over the library model.

    EN: The old study passed `t` with shape `(b, 1)`; the library contract is `(b,)`. This adapter
    flattens `t` at the boundary and exposes `.dim`, so the study code keeps its shape convention
    while the parameters and time features come from `flow_matching.models`.
    CN: 旧研究传入 `(b, 1)` 的 `t`，库契约为 `(b,)`。适配器在边界展平 `t` 并暴露 `.dim`，参数与时间特征
    全部来自 `flow_matching.models`。
    """

    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.dim = int(dim)
        self.inner = _VelocityMLP(self.dim, ModelConfig(hidden=int(hidden), depth=2, time_features=4))

    def forward(
        self,
        x: Float[torch.Tensor, "b d"],
        t: Float[torch.Tensor, "b 1"] | Float[torch.Tensor, "b"],
    ) -> Float[torch.Tensor, "b d"]:
        """EN: velocity at `(x, t)`; `t` may be `(b,)` or `(b, 1)`. CN: `(x,t)` 处速度；`t` 可为 `(b,)` 或 `(b,1)`。"""
        return self.inner(x, t.reshape(-1))


@torch.no_grad()
def rollout(
    model: nn.Module,
    *,
    nfe: int,
    sampler: str,
    device: str,
    seed: int,
    points: int = EVAL_POINTS,
) -> tuple[Float[np.ndarray, "points d"], float]:
    """Old `_rollout`: endpoint plus trajectory straightness."""
    generator = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn(points, model.dim, generator=generator, device=device)  # type: ignore[attr-defined]
    start = x.clone()
    length = torch.zeros(points, device=device)
    if sampler == "euler":
        for step in range(int(nfe)):
            t = torch.full((points, 1), step / float(nfe), device=device)
            update = model(x, t) / float(nfe)
            x = x + update
            length = length + update.norm(dim=1)
    elif sampler == "rk4":
        if int(nfe) % 4 != 0:
            raise ValueError("RK4 needs a multiple of four function evaluations")
        count = int(nfe) // 4
        dt = 1.0 / float(count)
        for step in range(count):
            t0 = step * dt
            t = torch.full((points, 1), t0, device=device)
            mid = torch.full((points, 1), t0 + 0.5 * dt, device=device)
            end = torch.full((points, 1), t0 + dt, device=device)
            k1 = model(x, t)
            k2 = model(x + 0.5 * dt * k1, mid)
            k3 = model(x + 0.5 * dt * k2, mid)
            k4 = model(x + dt * k3, end)
            update = (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            x = x + update
            length = length + update.norm(dim=1)
    else:
        raise ValueError(f"unknown sampler: {sampler!r}")
    displacement = (x - start).norm(dim=1)
    ratio = float((displacement / (length + 1e-12)).mean())
    return x.cpu().numpy(), ratio


def sliced_w2(first: Float[np.ndarray, "n d"], second: Float[np.ndarray, "m d"], *, projections: int, seed: int) -> float:
    """Old `_sliced_w2` via the library metric."""
    return float(SlicedW2(projections=projections, seed=seed)(first, second))


def energy(first: Float[np.ndarray, "n d"], second: Float[np.ndarray, "m d"]) -> float:
    """Old `_energy` via the library metric."""
    return float(EnergyDistance()(first, second))


def wasserstein2(first: Float[np.ndarray, "n d"], second: Float[np.ndarray, "m d"]) -> float:
    """Old `_wasserstein2` via the library metric."""
    return float(ExactW2()(first, second))


def mode_metrics(samples: Float[np.ndarray, "n d"], dim: int, *, modes: int = 8, sigma: float = 0.1) -> tuple[float, float, float]:
    """Old `_mode_metrics`: mode-weight L1, centre error, covariance error."""
    from .data.study import mode_centres

    centres = mode_centres(dim, modes)
    distance = np.sqrt(((samples[:, None, :] - centres[None, :, :]) ** 2).sum(-1))
    labels = distance.argmin(axis=1)
    weights = np.bincount(labels, minlength=len(centres)) / len(samples)
    weight_l1 = float(np.abs(weights - 1.0 / len(centres)).sum())
    means = np.stack([
        samples[labels == k].mean(axis=0) if np.any(labels == k) else np.full(dim, np.nan)
        for k in range(len(centres))
    ])
    mean_error = float(np.nanmean(np.linalg.norm(means - centres, axis=1)))
    covariances = np.stack([
        np.cov(samples[labels == k].T) if np.sum(labels == k) > dim else np.full((dim, dim), np.nan)
        for k in range(len(centres))
    ])
    covariance_error = float(np.nanmean(np.linalg.norm(covariances - sigma**2 * np.eye(dim), axis=(1, 2))))
    return weight_l1, mean_error, covariance_error


def train_cfm(
    dataset_name: str,
    arm: str,
    pool: int,
    seed: int,
    steps: int,
    data: Float[np.ndarray, "n d"],
    store: object | None,
    device: str,
    checkpoint: object,
) -> tuple[VelocityMLP, float]:
    """Old `_train`: train one flow for `steps` CFM steps and save a checkpoint.

    EN: Kept as a compatibility seam for the study drivers. `store` is a
    `flow_matching.couplings.store.PairStore`; `checkpoint` is a `Path`. New code should use
    `flow_matching.trainers.CFMTrainer` instead.
    CN: 研究驱动的兼容接缝。`store` 是 `flow_matching.couplings.store.PairStore`，`checkpoint` 是 `Path`；
    新代码应使用 `flow_matching.trainers.CFMTrainer`。
    """
    import time
    from pathlib import Path

    import torch

    from .couplings.store import make_pairs
    from .seeding import seed as seed_from
    from .seeding import seed_int

    torch.manual_seed(seed_int(dataset_name, arm, pool, seed, steps, "model"))
    dim = data.shape[1]
    model = VelocityMLP(dim).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=DEFAULT_LR)
    rng = np.random.default_rng(seed_from(dataset_name, arm, pool, seed, steps, "train"))
    batch = DEFAULT_BATCH
    started = time.perf_counter()
    for step in range(int(steps)):
        if arm == "independent" or store is None:
            x0 = rng.normal(size=(batch, dim))
            x1 = data[rng.integers(0, len(data), size=batch)]
        else:
            x0, x1 = make_pairs(store, step, data, rng)  # type: ignore[arg-type]
        x0_t = torch.as_tensor(x0, dtype=torch.float32, device=device)
        x1_t = torch.as_tensor(x1, dtype=torch.float32, device=device)
        t = torch.rand(batch, 1, device=device)
        x_t = (1.0 - t) * x0_t + t * x1_t
        loss = ((model(x_t, t) - (x1_t - x0_t)) ** 2).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    path = Path(checkpoint)  # type: ignore[arg-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "dim": dim}, path)
    return model, float(time.perf_counter() - started)


class DiT(nn.Module):
    """Old 4-D CIFAR DiT interface over `flow_matching.models.DiT`.

    EN: The old study used NCHW images and time `(b, 1, 1, 1)`; the library model uses flat
    `(b, 3072)` and time `(b,)`. This adapter converts at the boundary and is the only place the
    study's 4-D interface survives.
    CN: 旧研究使用 NCHW 图像与 `(b,1,1,1)` 时间，库模型使用展平 `(b,3072)` 与 `(b,)`。适配器在边界转换，
    是研究 4-D 接口唯一保留处。
    """

    def __init__(self, *, dim: int = 256, depth: int = 6, heads: int = 4, patch: int = 4,
                 channels: int = 3) -> None:
        super().__init__()
        from .models import DiT as _LibraryDiT

        if channels != 3:
            raise ValueError(f"DiT supports 3 channels, got {channels}")
        self.inner = _LibraryDiT(
            ModelConfig(kind="dit", base_channels=int(dim), blocks=int(depth), patch=int(patch), image_size=32)
        )

    def forward(
        self,
        x: Float[torch.Tensor, "b c h w"],
        t: Float[torch.Tensor, "b 1 1 1"] | Float[torch.Tensor, "b"],
    ) -> Float[torch.Tensor, "b c h w"]:
        flat = x.flatten(1)
        velocity = self.inner(flat, t.reshape(-1))
        return velocity.reshape(x.shape)


class Average(nn.Module):
    """Old `_Average` EMA interface over `flow_matching.trainers.EMA`.

    EN: The old code calls `update()` without a model argument and reads `.model`; the library EMA
    binds the source at construction.
    CN: 旧代码调用无参数的 `update()` 并读取 `.model`；库 EMA 在构造时绑定源模型。
    """

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        from .trainers.base import EMA as _LibraryEMA

        self._ema = _LibraryEMA(model, decay)
        self.decay = float(decay)
        self.model = self._ema.model

    def update(self) -> None:
        """EN: one library EMA update. CN: 一次库 EMA 更新。"""
        self._ema.update()


@torch.no_grad()
def mac_cost_images(
    model: nn.Module,
    x0: Float[torch.Tensor, "b c h w"],
    x1: Float[torch.Tensor, "b c h w"],
) -> Float[torch.Tensor, "b b"]:
    """Old `_mac_cost` for NCHW images via the library MAC cost."""
    from .couplings import mac_cost_fast

    return mac_cost_fast(model, x0.flatten(1), x1.flatten(1))


@torch.no_grad()
def teacher_bank_images(
    model: nn.Module,
    *,
    size: int,
    steps: int,
    device: str,
    key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Old `_teacher_bank`: noise and Euler endpoints, stored in float16."""
    import time
    from .seeding import seed_int as _seed_int

    noise = torch.empty(size, 3, 32, 32, dtype=torch.float16, device=device)
    ends = torch.empty_like(noise)
    generator = torch.Generator(device=device).manual_seed(_seed_int("cifar-bank", key))
    chunk = 5000
    started = time.perf_counter()
    for start in range(0, size, chunk):
        count = min(chunk, size - start)
        z = torch.randn(count, 3, 32, 32, generator=generator, device=device)
        x = z.clone()
        for step in range(int(steps)):
            t = torch.full((count, 1, 1, 1), step / float(steps), device=device)
            x = x + model(x, t) / float(steps)
        noise[start:start + count] = z.half()
        ends[start:start + count] = x.half()
    _ = time.perf_counter() - started  # timing stays the caller's responsibility
    return noise, ends
