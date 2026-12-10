"""Shared trainer machinery: device, EMA, CFM target/loss, sampling and checkpoints.

EN: This module holds the small pieces every trainer needs: device resolution, an exponential
moving average of a velocity model, the conditional-flow-matching (CFM) interpolant and loss, an
Euler/RK4 sampler, and a checkpoint that persists model, optimiser and EMA state. It contains no
training loop; `cfm.py`, `weighted.py` and `learned_cost.py` own those.

CN: 本模块只提供训练器共用的小部件：设备解析、速度模型的指数滑动平均、CFM 插值与损失、
Euler/RK4 采样器，以及持久化模型/优化器/EMA 的检查点。训练循环在 `cfm.py`、`weighted.py`
和 `learned_cost.py` 中。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, cast

import numpy as np
import torch
from jaxtyping import Float
from torch import nn

from ..contracts import SamplerName

CHECKPOINT_NAME = "trainer.pt"


def require_trainable(module: nn.Module, *, name: str) -> nn.Module:
    """Return `module` after checking it is a parameterised ``nn.Module``.

    EN: Trainers need parameters and an optimiser; a parameterless module is a configuration
    error, not a valid model. This is the single implementation of that invariant.
    CN: 训练器需要参数与优化器；无参数模块是配置错误，不是合法模型。该检查只在这里实现一次。
    """
    if not isinstance(module, nn.Module):
        raise TypeError(f"{name} must be a torch.nn.Module, got {type(module).__name__}")
    if next(module.parameters(), None) is None:
        raise ValueError(f"{name} must have at least one parameter")
    return module


def resolve_device(device: str | torch.device) -> torch.device:
    """Resolve `"auto"` to CUDA when available and validate an explicit request.

    CN: 将 `"auto"` 解析为可用时的 CUDA，并校验显式请求。
    """
    if isinstance(device, torch.device):
        resolved = device
    elif device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA was requested but is not available (device={device!r})")
    return resolved


def module_dtype(module: nn.Module) -> torch.dtype:
    """Return the dtype of the first parameter, or float32 for a parameter-free module.

    CN: 返回第一个参数的类型；无参数模块返回 float32。
    """
    for parameter in module.parameters():
        return parameter.dtype
    return torch.float32


def total_grad_norm(module: nn.Module) -> float:
    """L2 norm of every gradient currently attached to `module`.

    CN: `module` 当前所有梯度的 L2 范数。
    """
    norms = [
        parameter.grad.detach().norm()
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    if not norms:
        return 0.0
    return float(torch.stack(norms).norm())


class EMA:
    """Exponential moving average of a module's parameters, with warm-up bias correction.

    EN: The average is a deep copy of the model with `requires_grad=False`. With `warmup=True`
    each update uses `decay_t = min(decay, (1 + n) / (10 + n))` (the CIFAR/headroom rule) so the
    average tracks the model during the first steps. The slower evaluation EMA uses
    `warmup=False`, so its decay is not clipped and it remains distinct from the coupling EMA.

    CN: 平均值是模型的深拷贝（`requires_grad=False`）。每次更新使用
    `decay_t = min(decay, (1 + n) / (10 + n))`，使前几步的平均值贴近模型，而不是停在初始化。
    """

    def __init__(self, model: nn.Module, decay: float, *, warmup: bool = True) -> None:
        if not 0.0 < float(decay) <= 1.0:
            raise ValueError(f"EMA decay must be in (0, 1], got {decay}")
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.updates = 0
        self._source = list(model.parameters())
        self._target = list(self.model.parameters())
        if len(self._source) != len(self._target):
            raise RuntimeError("EMA copy does not match the source module")

    @torch.no_grad()
    def update(self) -> None:
        """Apply one bias-corrected EMA update from the source model.

        CN: 从源模型做一次带偏差校正的 EMA 更新。
        """
        self.updates += 1
        decay = self.decay
        if self.warmup:
            decay = min(decay, (1.0 + self.updates) / (10.0 + self.updates))
        for target, source in zip(self._target, self._source):
            target.lerp_(source, 1.0 - decay)

    def to(self, device: torch.device) -> EMA:
        """Move the averaged model to `device` and rebind the parameter lists.

        CN: 将平均模型移到 `device`，并重新绑定参数列表。
        """
        self.model.to(device)
        self._target = list(self.model.parameters())
        return self

    def state_dict(self) -> dict[str, object]:
        """Average parameters plus the update counter.

        CN: 平均参数与更新计数。
        """
        return {"model": self.model.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore the average written by `state_dict`.

        CN: 恢复 `state_dict` 写入的平均值。
        """
        model_state = state.get("model")
        if not isinstance(model_state, Mapping):
            raise ValueError("EMA state is missing its model state")
        self.model.load_state_dict(cast(Mapping[str, torch.Tensor], model_state))
        updates = state.get("updates", 0)
        if not isinstance(updates, int):
            raise ValueError(f"EMA update counter must be an int, got {type(updates).__name__}")
        self.updates = updates


def cfm_target(
    x0: Float[torch.Tensor, "b d"],
    x1: Float[torch.Tensor, "b d"],
    t: Float[torch.Tensor, " b"],
) -> tuple[Float[torch.Tensor, "b d"], Float[torch.Tensor, "b d"]]:
    """Linear CFM interpolant and its velocity target.

    EN: Returns `(x_t, x1 - x0)` with `x_t = (1 - t) x0 + t x1`; `t` has shape `(b,)` and is
    broadcast over every non-batch axis.

    CN: 返回 `(x_t, x1 - x0)`，其中 `x_t = (1 - t) x0 + t x1`；`t` 形状为 `(b,)`，在非批次轴上广播。
    """
    if x0.shape != x1.shape:
        raise ValueError(f"x0 and x1 must have the same shape, got {tuple(x0.shape)} and {tuple(x1.shape)}")
    if x0.ndim < 2:
        raise ValueError(f"pairs must have a batch axis and at least one feature axis, got {tuple(x0.shape)}")
    if t.shape != (x0.shape[0],):
        raise ValueError(f"t must have shape ({x0.shape[0]},), got {tuple(t.shape)}")
    view = t.reshape(t.shape[0], *([1] * (x0.ndim - 1)))
    return (1.0 - view) * x0 + view * x1, x1 - x0


def cfm_per_pair_loss(
    prediction: Float[torch.Tensor, "b d"],
    target: Float[torch.Tensor, "b d"],
) -> Float[torch.Tensor, " b"]:
    """Squared velocity error, averaged over the feature axes of each pair.

    CN: 每个配对在特征轴上的平均速度平方误差。
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target must have the same shape, got {tuple(prediction.shape)} "
            f"and {tuple(target.shape)}"
        )
    if prediction.ndim != 2:
        raise ValueError(f"losses are defined on (b, d) pairs, got {tuple(prediction.shape)}")
    return ((prediction - target) ** 2).mean(dim=1)


def validate_weights(weights: Float[torch.Tensor, " b"]) -> Float[torch.Tensor, " b"]:
    """Check that per-pair weights are finite, non-negative and not all zero.

    EN: A zero weight excludes a pair (the natural top-k mask for `mac_topk`); negative,
    non-finite and all-zero weights are rejected so a mis-built mask fails loudly.

    CN: 零权重表示排除一个配对（`mac_topk` 的自然掩码）；负值、非有限值与全零会被拒绝，
    这样错误的掩码会立即报错。
    """
    if weights.ndim != 1:
        raise ValueError(f"weights must be 1-D, got shape {tuple(weights.shape)}")
    if weights.shape[0] < 1:
        raise ValueError("weights must not be empty")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("weights must be finite")
    if bool((weights < 0).any()):
        raise ValueError("weights must be non-negative")
    if not bool((weights > 0).any()):
        raise ValueError("weights must contain at least one strictly positive entry")
    return weights


def cfm_loss(
    prediction: Float[torch.Tensor, "b d"],
    target: Float[torch.Tensor, "b d"],
    *,
    weights: Float[torch.Tensor, " b"] | None = None,
) -> Float[torch.Tensor, ""]:
    """Weighted CFM loss.

    EN: `weights=None` is the plain mean over pairs; otherwise the loss is
    `sum_i w_i loss_i / sum_i w_i`. Weights are validated the same way as
    `validate_weights`.

    CN: `weights=None` 是普通的逐配对平均；否则为 `sum_i w_i loss_i / sum_i w_i`。
    权重按 `validate_weights` 校验。
    """
    per_pair = cfm_per_pair_loss(prediction, target)
    if weights is None:
        return per_pair.mean()
    checked = validate_weights(weights)
    if checked.shape != per_pair.shape:
        raise ValueError(f"weights must have shape {tuple(per_pair.shape)}, got {tuple(checked.shape)}")
    return (checked * per_pair).sum() / checked.sum()


@torch.no_grad()
def sample_flow(
    model: nn.Module,
    *,
    dim: int,
    n: int,
    steps: int = 50,
    sampler: SamplerName = "euler",
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> Float[np.ndarray, "n d"]:
    """Integrate a velocity model from standard normal noise and return NumPy samples.

    EN: `steps` is the number of integration steps for both samplers; RK4 therefore uses four
    model evaluations per step. The model is evaluated with `t` of shape `(n,)` and restored to
    its previous train/eval mode afterwards.

    CN: 对两种采样器，`steps` 都是积分步数；因此 RK4 每步调用模型四次。模型的 `t` 形状为
    `(n,)`，采样结束后恢复原来的训练/评估模式。
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    resolved = resolve_device(device)
    dtype = module_dtype(model)
    generator = torch.Generator(device=resolved).manual_seed(int(seed))
    x = torch.randn((n, dim), generator=generator, device=resolved, dtype=dtype)
    was_training = model.training
    model.eval()
    try:
        dt = 1.0 / float(steps)
        time = torch.arange(steps + 1, device=resolved, dtype=dtype) * dt
        time[-1] = 1.0
        for index in range(steps):
            if sampler == "euler":
                t = time[index].expand(n)
                x = x + model(x, t) * dt
            elif sampler == "rk4":
                t0 = time[index].expand(n)
                t_mid = (time[index] + 0.5 * dt).expand(n)
                t_end = time[index + 1].expand(n)
                k1 = model(x, t0)
                k2 = model(x + 0.5 * dt * k1, t_mid)
                k3 = model(x + 0.5 * dt * k2, t_mid)
                k4 = model(x + dt * k3, t_end)
                x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                raise ValueError(f"unknown sampler {sampler!r}; expected 'euler' or 'rk4'")
    finally:
        model.train(was_training)
    return x.cpu().numpy()


@dataclass(frozen=True)
class CheckpointState:
    """The scalar and payload part of a loaded checkpoint.

    EN: `payload` carries trainer-specific extras (the feature dimension, the learned cost
    network). It is restricted to values `torch.load(weights_only=True)` accepts.

    CN: `payload` 保存训练器特有的附加状态（特征维数、学习到的代价网络），只能包含
    `torch.load(weights_only=True)` 接受的值。
    """

    step: int
    payload: Mapping[str, object] = field(default_factory=dict)


def save_checkpoint(
    directory: Path,
    *,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    ema: EMA,
    step: int,
    payload: Mapping[str, object] | None = None,
    eval_ema: EMA | None = None,
) -> Path:
    """Write model, optimiser, EMA(s) and step into `directory/trainer.pt` atomically.

    EN: `ema` is the coupling EMA; `eval_ema` is the slower evaluation EMA when the trainer keeps
    both. The key is omitted only when the trainer has a single EMA.
    CN: `ema` 是耦合 EMA；`eval_ema` 是训练器同时维护的较慢评估 EMA。只有单 EMA 的训练器才省略该键。
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CHECKPOINT_NAME
    temporary = path.with_name(path.name + ".tmp")
    state: dict[str, object] = {
        "model": model.state_dict(),
        "optimiser": optimiser.state_dict(),
        "ema": ema.state_dict(),
        "ema_eval": eval_ema.state_dict() if eval_ema is not None else None,
        "step": int(step),
        "payload": dict(payload or {}),
    }
    torch.save(state, temporary)
    temporary.replace(path)
    return path


def load_checkpoint(
    directory: Path,
    *,
    model: nn.Module,
    optimiser: torch.optim.Optimizer,
    ema: EMA,
    device: torch.device,
    eval_ema: EMA | None = None,
) -> CheckpointState:
    """Restore model, optimiser and EMA(s) from `directory/trainer.pt`.

    EN: Returns the step count and the trainer-specific payload. The checkpoint is loaded with
    `weights_only=True`; it is data, never code.

    CN: 返回步数与训练器特有的 payload。检查点用 `weights_only=True` 读取，它只是数据，不是代码。
    """
    path = Path(directory) / CHECKPOINT_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no trainer checkpoint at {path}")
    raw = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError(f"checkpoint {path} is not a state dictionary")
    state = cast(dict[str, object], raw)
    missing = [key for key in ("model", "optimiser", "ema", "step") if key not in state]
    if missing:
        raise ValueError(f"checkpoint {path} is missing {missing}")
    step = state["step"]
    if not isinstance(step, int):
        raise ValueError(f"checkpoint step must be an int, got {type(step).__name__}")
    model_state = state["model"]
    optimizer_state = state["optimiser"]
    ema_state = state["ema"]
    if not isinstance(model_state, Mapping):
        raise ValueError("checkpoint model state must be a mapping")
    if not isinstance(optimizer_state, Mapping):
        raise ValueError("checkpoint optimiser state must be a mapping")
    if not isinstance(ema_state, Mapping):
        raise ValueError("checkpoint EMA state must be a mapping")
    model.load_state_dict(cast(Mapping[str, torch.Tensor], model_state))
    optimiser.load_state_dict(cast(dict[str, object], optimizer_state))
    ema.load_state_dict(cast(Mapping[str, object], ema_state))
    if eval_ema is not None:
        eval_state = state.get("ema_eval")
        if not isinstance(eval_state, Mapping):
            raise ValueError("checkpoint has no evaluation EMA (`ema_eval`)")
        eval_ema.load_state_dict(cast(Mapping[str, object], eval_state))
    raw_payload = state.get("payload", {})
    if not isinstance(raw_payload, Mapping):
        raise ValueError("checkpoint payload must be a mapping")
    return CheckpointState(step=step, payload=cast(Mapping[str, object], raw_payload))


def finite_or_nan(value: torch.Tensor | float) -> float:
    """Convert a tensor scalar to `float`, mapping non-finite values to NaN.

    CN: 将张量标量转成 `float`，非有限值映射为 NaN。
    """
    number = float(value)
    return number if math.isfinite(number) else math.nan


def nfe_to_steps(nfe: int, sampler: SamplerName) -> int:
    """Convert a function-evaluation budget to integration steps.

    EN: Euler costs one evaluation per step; RK4 costs four. The user-facing budget is NFE, so
    a request for 10 NFE means 10 Euler steps or 3 RK4 steps (12 evaluations). Values are rounded
    up so the budget is met, not undershot.
    CN: Euler 每步一次评估，RK4 每步四次。用户配置的是 NFE，因此 10 NFE 对应 10 个 Euler 步或
    3 个 RK4 步（12 次评估）。向上取整，保证达到而不是低于预算。
    """
    if nfe < 1:
        raise ValueError(f"nfe must be >= 1, got {nfe}")
    if sampler == "euler":
        return int(nfe)
    if sampler == "rk4":
        return max(1, math.ceil(int(nfe) / 4.0))
    raise ValueError(f"unknown sampler {sampler!r}; expected 'euler' or 'rk4'")
