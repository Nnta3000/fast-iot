"""CFM trainer: conditional flow matching with EMA, hooks and checkpointing.

EN: `CFMTrainer` owns the velocity model, one Adam optimiser, the training EMA and the sampling
loop. A `Coupling` supplies the pairs; the trainer never re-pairs them and never materialises an
`m x n` plan. Statistics are reported through `TrainHook` callbacks, so the trainer never writes
files.

CN: `CFMTrainer` 拥有速度模型、一个 Adam 优化器、训练用 EMA 与采样循环。配对由 `Coupling` 提供，
训练器不重新配对，也不产生 `m x n` 计划。统计量通过 `TrainHook` 回调上报，训练器不写文件。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from jaxtyping import Float
from torch import nn

from ...config import CFMTrainerConfig
from ...contracts import (
    Coupling,
    CouplingContext,
    Dataset,
    PairBatch,
    SamplerName,
    TrainHook,
    TrainResult,
    TrainStats,
)
from ..base import (
    EMA,
    cfm_loss,
    cfm_target,
    finite_or_nan,
    load_checkpoint,
    module_dtype,
    resolve_device,
    sample_flow,
    save_checkpoint,
    require_trainable,
    total_grad_norm,
    validate_weights,
)


@dataclass(frozen=True)
class _StepOutcome:
    """What one training step reports to the fit loop."""

    loss: float
    grad_norm: float
    extra: Mapping[str, float]


class CFMTrainer:
    """Train a velocity model with the CFM objective and an EMA for evaluation.

    EN: Two EMAs are kept: the faster `ema` is the model a coupling sees
    (`CouplingContext.model`), and the slower `eval_ema` is the model `sample` integrates,
    matching the headroom CIFAR loop. The raw model is the one the optimiser updates.
    `fit` samples the pools once and converts them to tensors once; every step reuses them.
    The EMA is created in `__init__` (not in `fit`) so `load` can restore a checkpoint into a
    freshly constructed trainer; `fit` updates it, and `load` restores its parameters and count.

    CN: 训练器维护两个 EMA：较快的 `ema` 是耦合看到的模型（`CouplingContext.model`），较慢的
    `eval_ema` 是 `sample` 积分的模型，与 headroom CIFAR 循环一致；原始模型由优化器更新。
    `fit` 只采样一次池并只转换一次张量，之后每步复用。两个 EMA 都在 `__init__` 中创建（而非
    `fit`），这样 `load` 可以把检查点恢复到新建的训练器；`fit` 更新它们，`load` 恢复参数与计数。
    """

    model: nn.Module

    def __init__(self, model: nn.Module, config: CFMTrainerConfig, *, device: str = "auto") -> None:
        self.model = require_trainable(model, name="model")
        self.config = config
        self.device: torch.device = resolve_device(device)
        self.model.to(self.device)
        self.ema = EMA(model, config.ema_decay)
        self.eval_ema = EMA(model, config.ema_eval_decay, warmup=False)
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self._step = 0
        self._dim: int | None = None
        self._last_loss = math.nan
        self._last_grad_norm = math.nan
        self.coupling: Coupling | None = None

    # ------------------------------------------------------------------ fit

    def fit(
        self,
        dataset: Dataset,
        coupling: Coupling | None = None,
        *,
        steps: int,
        seed: int,
        batch_size: int,
        device: str = "auto",
        hooks: Sequence[TrainHook] = (),
    ) -> TrainResult:
        """Train for `steps` new steps from the current state.

        EN: `steps` counts new steps, so `load()` followed by `fit(steps=remaining)` continues
        from the saved model, optimiser, EMA and step. The data and noise pools are re-sampled
        from `seed`, so a resumed call is not bit-identical to an uninterrupted run unless the
        caller manages the seed. `TrainStats.step` is 1-based and cumulative. Stats are logged
        when the absolute step is a multiple of `config.log_every`, and always on the final step
        of this call.

        CN: `steps` 是本次新增步数，因此 `load()` 后接 `fit(steps=remaining)` 会从保存的模型、
        优化器、EMA 与步数继续。数据池和噪声池按 `seed` 重新采样，所以除非调用方管理种子，
        续训不会与不间断运行逐位相同。`TrainStats.step` 为从 1 开始的累计步数。绝对步数是
        `config.log_every` 的倍数时记录，本次调用的最后一步也一定记录。
        """
        coupling = self.coupling if coupling is None else coupling
        if coupling is None:
            raise ValueError("CFMTrainer.fit needs a coupling (pass it or set trainer.coupling)")
        steps = int(steps)
        batch_size = int(batch_size)
        if steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self._check_device(device)
        rng = np.random.default_rng(int(seed))
        x0_pool, x1_pool = self._make_pools(dataset, batch_size=batch_size, rng=rng)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        history: list[TrainStats] = []
        if steps == 0:
            return self._result(history)
        for offset in range(steps):
            step = self._step + offset
            context = CouplingContext(
                x0_pool=x0_pool,
                x1_pool=x1_pool,
                model=self.ema.model,
                step=step,
                rng=rng,
                device=self.device,
            )
            batch = coupling.pairs(context, batch_size=batch_size)
            outcome = self._train_step(batch, generator=generator)
            self.ema.update()
            self.eval_ema.update()
            self._last_loss = outcome.loss
            self._last_grad_norm = outcome.grad_norm
            finished = step + 1
            if finished % self.config.log_every == 0 or offset == steps - 1:
                stats = TrainStats(
                    step=finished,
                    loss=outcome.loss,
                    lr=float(self.optimiser.param_groups[0]["lr"]),
                    grad_norm=outcome.grad_norm,
                    extra=dict(outcome.extra),
                )
                history.append(stats)
                for hook in hooks:
                    hook(stats)
        self._step += steps
        return self._result(history)

    def _result(self, history: Sequence[TrainStats]) -> TrainResult:
        """Assemble the `TrainResult` for the fit call."""
        return TrainResult(
            steps=self._step,
            final_loss=self._last_loss,
            metrics={"final_loss": self._last_loss, "grad_norm": self._last_grad_norm},
            history=tuple(history),
        )

    def _train_step(
        self,
        batch: PairBatch,
        *,
        generator: torch.Generator,
    ) -> _StepOutcome:
        """One optimiser step: interpolate, predict, backwards, update."""
        x0, x1, weights = self._prepare_batch(batch)
        dtype = module_dtype(self.model)
        t = torch.rand((x0.shape[0],), generator=generator, device=self.device, dtype=dtype)
        x_t, target = cfm_target(x0, x1, t)
        prediction = self.model(x_t, t)
        loss = self._compute_loss(prediction, target, weights)
        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = total_grad_norm(self.model)
        self.optimiser.step()
        extra = {"batch": float(x0.shape[0])}
        extra.update({str(key): float(value) for key, value in batch.info.items()})
        return _StepOutcome(
            loss=finite_or_nan(loss.detach()),
            grad_norm=grad_norm,
            extra=extra,
        )

    def _compute_loss(
        self,
        prediction: Float[torch.Tensor, "b d"],
        target: Float[torch.Tensor, "b d"],
        weights: Float[torch.Tensor, " b"] | None,
    ) -> Float[torch.Tensor, ""]:
        """CFM loss; a weighted coupling is honoured by default.

        CN: CFM 损失；默认会使用加权耦合提供的权重。
        """
        return cfm_loss(prediction, target, weights=weights)

    def _prepare_batch(
        self,
        batch: PairBatch,
    ) -> tuple[
        Float[torch.Tensor, "b d"],
        Float[torch.Tensor, "b d"],
        Float[torch.Tensor, " b"] | None,
    ]:
        """Validate one `PairBatch` and move it to the trainer's device and dtype."""
        if not isinstance(batch, PairBatch):
            raise TypeError(f"coupling.pairs must return PairBatch, got {type(batch).__name__}")
        x0 = batch.x0
        x1 = batch.x1
        if x0.ndim < 2 or x1.ndim < 2:
            raise ValueError(
                f"pairs need a batch axis and feature axes, got {tuple(x0.shape)} and {tuple(x1.shape)}"
            )
        if x0.shape != x1.shape:
            raise ValueError(f"x0 and x1 must have the same shape, got {tuple(x0.shape)} and {tuple(x1.shape)}")
        if x0.shape[0] < 1:
            raise ValueError("a coupling must return at least one pair")
        if not x0.is_floating_point() or not x1.is_floating_point():
            raise ValueError("pairs must be floating-point tensors")
        dtype = module_dtype(self.model)
        x0 = x0.to(device=self.device, dtype=dtype)
        x1 = x1.to(device=self.device, dtype=dtype)
        weights = batch.weights
        if weights is not None:
            if weights.ndim != 1 or weights.shape[0] != x0.shape[0]:
                raise ValueError(
                    f"weights must have shape ({x0.shape[0]},), got {tuple(weights.shape)}"
                )
            weights = validate_weights(weights.to(device=self.device, dtype=dtype))
        return x0, x1, weights

    def _make_pools(
        self,
        dataset: Dataset,
        *,
        batch_size: int,
        rng: np.random.Generator,
    ) -> tuple[Float[torch.Tensor, "n d"], Float[torch.Tensor, "n d"]]:
        """Sample the noise and data pools once and convert them to tensors once.

        EN: The data pool is the dataset's full training split (`spec.n_train`), because
        pool-based couplings (global OT) need the whole set. The noise pool has the same size.

        CN: 数据池是数据集的完整训练划分（`spec.n_train`），因为池化耦合（全局 OT）需要全集；
        噪声池大小相同。
        """
        count = max(int(dataset.spec.n_train), int(batch_size))
        target = np.asarray(dataset.sample(count, split="train", rng=rng))
        if target.ndim != 2:
            raise ValueError(f"dataset.sample must return (n, d), got shape {tuple(target.shape)}")
        if target.shape[0] != count:
            raise ValueError(f"dataset returned {target.shape[0]} points, requested {count}")
        if target.shape[1] < 1:
            raise ValueError("dataset points must have at least one feature")
        if not np.isfinite(target).all():
            raise ValueError("dataset sample contains non-finite values")
        dimension = target.shape[1]
        if self._dim is not None and dimension != self._dim:
            raise ValueError(f"dataset dimension changed from {self._dim} to {dimension}")
        self._dim = dimension
        dtype = module_dtype(self.model)
        noise = rng.normal(size=target.shape)
        x0_pool = torch.as_tensor(noise, dtype=dtype, device=self.device)
        x1_pool = torch.as_tensor(target, dtype=dtype, device=self.device)
        return x0_pool, x1_pool

    def _check_device(self, device: str) -> None:
        """Reject a fit device that disagrees with the constructed trainer."""
        if device == "auto":
            return
        resolved = resolve_device(device)
        if resolved != self.device:
            raise ValueError(
                f"this trainer was constructed on {self.device}; construct a new trainer with "
                f"device={str(device)!r} instead of changing it in fit()"
            )

    # --------------------------------------------------------------- sample

    def sample(
        self,
        n: int,
        *,
        steps: int = 50,
        seed: int = 0,
        sampler: SamplerName = "euler",
    ) -> Float[np.ndarray, "n d"]:
        """Draw `n` samples from the evaluation EMA.

        EN: The feature dimension is learned in `fit`; calling `sample` before `fit` (or a
        checkpoint load) raises a clear error. The slower evaluation EMA is used, not the raw
        model or the coupling EMA.

        CN: 特征维数在 `fit` 中获得；在 `fit`（或加载检查点）之前调用 `sample` 会明确报错。
        使用较慢的评估 EMA，而不是原始模型或耦合 EMA。
        """
        if self._dim is None:
            raise RuntimeError(
                "the feature dimension is unknown; call fit() or load a checkpoint written "
                "after fit() before sample()"
            )
        return sample_flow(
            self.eval_ema.model,
            dim=self._dim,
            n=n,
            steps=steps,
            sampler=sampler,
            seed=seed,
            device=self.device,
        )

    # ----------------------------------------------------------- checkpoint

    def save(self, directory: Path) -> None:
        """Persist model, optimiser, EMA and step count.

        CN: 保存模型、优化器、EMA 与步数。
        """
        save_checkpoint(
            directory,
            model=self.model,
            optimiser=self.optimiser,
            ema=self.ema,
            eval_ema=self.eval_ema,
            step=self._step,
            payload=self._payload(),
        )

    def load(self, directory: Path) -> None:
        """Restore the state written by `save`.

        CN: 恢复 `save` 写入的状态。
        """
        state = load_checkpoint(
            directory,
            model=self.model,
            optimiser=self.optimiser,
            ema=self.ema,
            eval_ema=self.eval_ema,
            device=self.device,
        )
        self._step = state.step
        self._restore_payload(state.payload)

    def _payload(self) -> dict[str, object]:
        """Trainer-specific checkpoint entries."""
        return {"dim": self._dim}

    def _restore_payload(self, payload: Mapping[str, object]) -> None:
        """Restore trainer-specific checkpoint entries."""
        dimension = payload.get("dim")
        if dimension is None:
            return
        if not isinstance(dimension, int):
            raise ValueError(f"checkpoint dimension must be an int, got {type(dimension).__name__}")
        self._dim = dimension
