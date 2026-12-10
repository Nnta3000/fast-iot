"""Trajectory straightness: a model diagnostic, not a `Metric`.

CN: 直线度是**模型诊断**而非纯 `Metric`：它需要模型和起点维度，`contracts.Metric` 只接收两个数组。
EN: Straightness is a **model diagnostic**, not a pure `Metric`: it needs a model and the dimension
of the start distribution, while `contracts.Metric` only receives two sample arrays. The deviation is
deliberate and documented; `build_metric` still returns the diagnostic for the `straightness` kind so
the experiment layer can chain it explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..contracts import VelocityModel

__all__ = ["Straightness"]


@dataclass
class Straightness:
    """Mean displacement / path-length ratio of an Euler rollout.

    EN: Start `count` standard-normal points in `R^dim`, integrate `dx/dt = v(x, t)` with `steps`
    explicit Euler steps on `[0, 1]` and return the mean of `||x_1 - x_0|| / sum_t ||Δx_t||`.
    A constant velocity field gives exactly one; a curved field gives less than one. This is the
    2-D analogue of `experiments/studies/flow_matching/run.py::_rollout` and the CIFAR analogue in
    `experiments/studies/flow_matching_headroom/cifar.py::_straightness`.
    CN: 在 `R^dim` 中抽取 `count` 个标准正态起点，用 `steps` 步显式 Euler 在 `[0, 1]` 上积分
    `dx/dt = v(x, t)`，返回 `||x_1 - x_0|| / sum_t ||Δx_t||` 的均值。常速度场恰为 1，弯曲场小于 1。
    这是源研究 2-D `_rollout` 与 CIFAR `_straightness` 的库内版本。
    """

    steps: int = 32
    count: int = 256
    seed: int = 0
    name: str = field(init=False, default="straightness")

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.count < 1:
            raise ValueError(f"count must be >= 1, got {self.count}")

    @torch.no_grad()
    def __call__(
        self,
        model: VelocityModel,
        *,
        dim: int,
        device: str = "auto",
        count: int | None = None,
        seed: int | None = None,
    ) -> float:
        """Measure straightness on one Euler rollout.

        CN: 在一条 Euler 轨迹上测量直线度。

        Args:
            model: a `VelocityModel`; called as `model(x, t)` with `x` shape `(n, dim)` and `t`
                shape `(n,)`.
            dim: dimension of the start distribution.
            device: torch device string, or `"auto"` to follow the model's parameters (CPU fallback).
            count: override the configured number of trajectories.
            seed: override the configured RNG seed.

        Returns:
            The mean displacement / path-length ratio in `[0, 1]` (zero only for a zero field).

        Raises:
            ValueError: if `dim`, `count` or the model output shape is invalid.
            TypeError: if the model does not return a tensor.
        """
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        trajectories = self.count if count is None else count
        if trajectories < 1:
            raise ValueError(f"count must be >= 1, got {trajectories}")
        rollout_seed = self.seed if seed is None else seed

        resolved = _resolve_device(model, device)
        generator = torch.Generator(device=resolved).manual_seed(int(rollout_seed))
        x = torch.randn(trajectories, dim, generator=generator, device=resolved)
        start = x.clone()
        length = torch.zeros(trajectories, device=resolved, dtype=x.dtype)
        dt = 1.0 / float(self.steps)
        for step in range(self.steps):
            t = torch.full((trajectories,), step * dt, device=resolved, dtype=x.dtype)
            velocity = model(x, t)
            if not isinstance(velocity, torch.Tensor):
                raise TypeError(f"model must return a torch.Tensor, got {type(velocity).__name__}")
            if velocity.shape != x.shape:
                raise ValueError(
                    f"model output shape {tuple(velocity.shape)} does not match input "
                    f"shape {tuple(x.shape)}"
                )
            update = velocity * dt
            x = x + update
            length = length + update.flatten(1).norm(dim=1)

        displacement = (x - start).flatten(1).norm(dim=1)
        ratio = displacement / (length + 1e-12)
        return float(ratio.mean())


def _resolve_device(model: VelocityModel, device: str) -> torch.device:
    """Resolve `"auto"` from the model's parameters, falling back to CUDA/CPU.

    CN: `"auto"` 时按模型参数所在设备解析，否则回退到 CUDA/CPU。

    Args:
        model: the velocity model.
        device: explicit device string or `"auto"`.

    Returns:
        The torch device the rollout should run on.
    """
    if device != "auto":
        return torch.device(device)
    if isinstance(model, torch.nn.Module):
        parameter = next(model.parameters(), None)
        if parameter is not None:
            return parameter.device
        buffer = next(model.buffers(), None)
        if buffer is not None:
            return buffer.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
