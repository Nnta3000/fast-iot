"""One-step drifting trainer.

EN: This implements the training loop of Deng et al., *Generative Modeling via Drifting*
(2026): a single-pass generator is trained by regressing its output to a stop-gradient target
moved by a kernel drifting field. There is no time variable, no coupling and no ODE solver.
CN: 实现 Deng et al. 2026 的 drifting 训练循环：单步生成器回归到由核漂移场移动的 stop-gradient 目标。
没有时间变量、没有 coupling，也没有 ODE 求解器。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from jaxtyping import Float
from torch import nn, Tensor

from ...config import DriftTrainerConfig
from ...contracts import Coupling, Dataset, FeatureExtractor, TrainHook, TrainResult, TrainStats
from ..base import (
    EMA,
    finite_or_nan,
    load_checkpoint,
    module_dtype,
    require_trainable,
    resolve_device,
    save_checkpoint,
    total_grad_norm,
)
from .features import build_feature_extractor
from .field import compute_drift_multi, compute_score_drift

__all__ = ["DriftTrainer"]


class DriftTrainer:
    """Train a one-step generator with the kernel drifting loss.

    EN: The generated batch is the negative set; `config.n_pos` real samples are drawn from
    `Dataset` each step. The feature extractor is frozen in this package slice; identity is the
    default. The loss is computed per feature tensor and summed.
    CN: 生成批次是负样本；每步从 `Dataset` 抽 `config.n_pos` 个真实正样本。本包内特征提取器冻结，默认恒等；
    每个特征张量单独计算损失并求和。
    """

    model: nn.Module

    def __init__(
        self,
        model: nn.Module,
        config: DriftTrainerConfig,
        *,
        feature_extractor: FeatureExtractor | None = None,
        device: str = "auto",
    ) -> None:
        self.model = require_trainable(model, name="model")
        self.config = config
        self.device = resolve_device(device)
        self.model.to(self.device)
        self.feature_extractor = feature_extractor or build_feature_extractor(config.feature_kind)
        if isinstance(self.feature_extractor, nn.Module):
            self.feature_extractor.to(self.device).eval().requires_grad_(False)
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.ema = EMA(self.model, config.ema_decay)
        self._step = 0
        self._dim = int(getattr(self.model, "dim", 0))
        self._last_loss = math.nan
        self._last_drift = math.nan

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
        """Train for `steps` new drifting steps.

        EN: A coupling is rejected: drifting is not a pair-based flow-matching method. The
        random seed controls both the noise stream and the positive samples.
        CN: 拒绝 coupling：drifting 不是基于配对的 flow matching。随机种子同时控制噪声流与正样本。
        """
        if coupling is not None:
            raise ValueError("DriftTrainer does not use a coupling; pass coupling=None")
        self._check_device(device)
        steps = int(steps)
        batch_size = int(batch_size)
        if steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self._dim = int(dataset.spec.dim)
        dtype = module_dtype(self.model)
        rng = np.random.default_rng(int(seed))
        noise_generator = torch.Generator(device=self.device).manual_seed(int(seed))
        field_generator = torch.Generator(device=self.device).manual_seed(int(seed) + 1)
        history: list[TrainStats] = []
        if steps == 0:
            return self._result(history)

        for offset in range(steps):
            epsilon = torch.randn(
                (batch_size, self._dim), generator=noise_generator, device=self.device, dtype=dtype
            )
            x = self.model(epsilon)
            if x.shape != epsilon.shape:
                raise RuntimeError(
                    f"generator returned {tuple(x.shape)}, expected {tuple(epsilon.shape)}"
                )
            positive_np = dataset.sample(
                int(self.config.n_pos), split="train", rng=rng
            )
            positive = torch.as_tensor(positive_np, dtype=dtype, device=self.device)

            feature_x = self._features(x)
            with torch.no_grad():
                feature_pos = self._features(positive)
                feature_neg = self._features(x.detach())
            if len(feature_x) != len(feature_pos) or len(feature_x) != len(feature_neg):
                raise RuntimeError("feature extractor returned inconsistent feature counts")

            loss = torch.zeros((), dtype=dtype, device=self.device)
            drift_sq = torch.zeros((), dtype=dtype, device=self.device)
            for current, pos, neg in zip(feature_x, feature_pos, feature_neg, strict=True):
                if current.shape != pos.shape or current.shape != neg.shape:
                    raise RuntimeError(
                        "all feature tensors must have the same shape; got "
                        f"{tuple(current.shape)}, {tuple(pos.shape)}, {tuple(neg.shape)}"
                    )
                with torch.no_grad():
                    if self.config.field_kind == "paper":
                        drift = compute_drift_multi(
                            current.detach(),
                            pos,
                            neg,
                            temperatures=self.config.temperatures,
                            ignore_self=True,
                        )
                    else:
                        temperature = float(self.config.temperatures[0])
                        if self.config.field_kind == "score_z":
                            noise = torch.randn(
                                current.shape,
                                generator=field_generator,
                                device=current.device,
                                dtype=current.dtype,
                            )
                            z = current.detach() + temperature * noise
                        elif self.config.field_kind == "score_x":
                            z = current.detach()
                        else:  # pragma: no cover - DriftTrainerConfig validates the value
                            raise RuntimeError(
                                f"unknown field_kind {self.config.field_kind!r}"
                            )
                        drift = compute_score_drift(
                            z,
                            pos,
                            neg,
                            temperature=temperature,
                            ignore_self=True,
                        )
                target = (current.detach() + drift).detach()
                loss = loss + ((current - target) ** 2).mean()
                drift_sq = drift_sq + drift.square().mean()

            self.optimiser.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = total_grad_norm(self.model)
            self.optimiser.step()
            self.ema.update()
            self._last_loss = finite_or_nan(loss.detach())
            self._last_drift = finite_or_nan(drift_sq.detach())
            finished = self._step + offset + 1
            if finished % self.config.log_every == 0 or offset == steps - 1:
                stats = TrainStats(
                    step=finished,
                    loss=self._last_loss,
                    lr=float(self.optimiser.param_groups[0]["lr"]),
                    grad_norm=grad_norm,
                    extra={"drift_norm": self._last_drift, "batch": float(batch_size)},
                )
                history.append(stats)
                for hook in hooks:
                    hook(stats)
        self._step += steps
        return self._result(history)

    def _features(self, x: Float[Tensor, "b d"]) -> tuple[Tensor, ...]:
        """EN: feature tensors for one batch. CN: 一个批次的特征张量。"""
        values = self.feature_extractor(x)  # type: ignore[operator]
        if isinstance(values, Tensor):
            return (values,)
        return tuple(values)

    def _check_device(self, device: str) -> bool:
        """EN: reject a device switch after construction. CN: 构造后拒绝切换设备。"""
        resolved = resolve_device(device)
        if resolved != self.device:
            raise ValueError(
                f"trainer was constructed on {self.device}, got device={device!r}; "
                "construct a new trainer for another device"
            )
        return True

    def _result(self, history: Sequence[TrainStats]) -> TrainResult:
        """Assemble the fit result."""
        return TrainResult(
            steps=self._step,
            final_loss=self._last_loss,
            metrics={"final_loss": self._last_loss, "drift_norm": self._last_drift},
            history=tuple(history),
        )

    # ------------------------------------------------------------------ sample

    @torch.no_grad()
    def sample(
        self,
        n: int,
        *,
        steps: int = 1,
        seed: int = 0,
        sampler: str = "one_step",
    ) -> Float[np.ndarray, "n d"]:
        """Generate `n` samples from the evaluation EMA in one forward pass.

        EN: Drifting has no ODE; only `steps=1, sampler="one_step"` is valid. The slower EMA is
        the model used for generation, matching the flow-matching trainers; the raw model keeps
        producing the negatives during training.
        CN: drifting 没有 ODE，只接受 `steps=1, sampler="one_step"`。与 flow-matching 训练器一致，
        采样使用较慢的 EMA；原始模型继续在训练中生成负样本。
        """
        if int(steps) != 1:
            raise ValueError(f"DriftTrainer supports only steps=1, got {steps}")
        if sampler != "one_step":
            raise ValueError(f"DriftTrainer supports only sampler='one_step', got {sampler!r}")
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if self._dim < 1:
            raise RuntimeError("call fit before sample: the data dimension is unknown")
        model = self.ema.model
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        epsilon = torch.randn(
            (int(n), self._dim), generator=generator, device=self.device,
            dtype=module_dtype(model),
        )
        return model(epsilon).detach().cpu().numpy()

    # ------------------------------------------------------------------ checkpoint

    def save(self, directory: Path) -> None:
        """Persist model, optimiser, EMA and step."""
        save_checkpoint(
            directory,
            model=self.model,
            optimiser=self.optimiser,
            ema=self.ema,
            step=self._step,
            payload={"dim": self._dim},
        )

    def load(self, directory: Path) -> None:
        """Restore model, optimiser, EMA and step."""
        state = load_checkpoint(
            directory,
            model=self.model,
            optimiser=self.optimiser,
            ema=self.ema,
            device=self.device,
        )
        dim = state.payload.get("dim")
        if isinstance(dim, int):
            self._dim = dim
        self._step = state.step
