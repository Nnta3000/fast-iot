"""One-step MeanFlow / pixel-MeanFlow trainer.

EN: This implements the improved-MeanFlow objective with an x-prediction network. The network
outputs a denoised-image-like field `x`, which is converted to the average velocity
`u = (z - x) / t`. The compound field `V = u + (t-r) * d u / dt` is regressed to the
instantaneous velocity `v = epsilon - x`; the JVP is taken with respect to `(z, r, t)` along
`(v, 0, 1)` and stop-gradiented. Sampling is a single forward pass at `(r=0, t=1)`.
CN: 实现 improved-MeanFlow 目标与 x-prediction 网络。网络输出去噪图像场 `x`，再转换为平均速度
`u=(z-x)/t`；复合场 `V = u + (t-r) * du/dt` 回归到瞬时速度 `v = epsilon - x`。JVP 沿
`(v,0,1)` 对 `(z,r,t)` 求导，并对导数 stop-grad。采样是在 `(r=0,t=1)` 的一次前向。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor, nn

from ...config import MeanFlowTrainerConfig
from ...contracts import (
    Coupling,
    Dataset,
    MeanFlowModel,
    TrainHook,
    TrainResult,
    TrainStats,
)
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
from ..drift import DriftField, build_drift_field
from .drift import sample_drift_times, two_time_drift_loss

__all__ = ["MeanFlowTrainer", "sample_mean_flow_times"]


def sample_mean_flow_times(
    count: int,
    *,
    config: MeanFlowTrainerConfig,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Float[Tensor, " b"], Float[Tensor, " b"]]:
    """Sample `(t, r)` pairs for MeanFlow training.

    EN: `t` is logit-normal (`sigmoid(mean + std * N(0,1))`), clamped to
    `[min_time, 1]`. With probability `r_equal_prob`, `r=t`; otherwise `r` is uniform on
    `[0, t]`. `uniform_prob` replaces the pair with a uniform-`t`, conditional-uniform-`r` draw;
    `corner_prob` puts explicit mass at `(r=0, t=1)`. The clamp keeps the x-to-u conversion finite.
    CN: `t` 服从 logit-normal（`sigmoid(mean + std*N(0,1))`），并裁剪到 `[min_time,1]`。
    以 `r_equal_prob` 的概率取 `r=t`，否则在 `[0,t]` 上均匀取 `r`。`uniform_prob` 用均匀 `t`、
    条件均匀 `r` 的配对替换；`corner_prob` 在 `(r=0,t=1)` 放显式质量。裁剪保证 x 到 u 的转换有限。
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    t = torch.sigmoid(
        float(config.t_mean)
        + float(config.t_std)
        * torch.randn(count, generator=generator, device=device, dtype=dtype)
    ).clamp(min=float(config.min_time), max=1.0)
    r = t * torch.rand(count, generator=generator, device=device, dtype=dtype)
    equal = (
        torch.rand(count, generator=generator, device=device, dtype=dtype)
        < float(config.r_equal_prob)
    )
    r = torch.where(equal, t, r)
    if config.uniform_prob > 0.0:
        uniform = (
            torch.rand(count, generator=generator, device=device, dtype=dtype)
            < float(config.uniform_prob)
        )
        t_uniform = torch.rand(
            count, generator=generator, device=device, dtype=dtype
        ).clamp(min=float(config.min_time), max=1.0)
        r_uniform = t_uniform * torch.rand(
            count, generator=generator, device=device, dtype=dtype
        )
        t = torch.where(uniform, t_uniform, t)
        r = torch.where(uniform, r_uniform, r)
    if config.corner_prob > 0.0:
        corner = (
            torch.rand(count, generator=generator, device=device, dtype=dtype)
            < float(config.corner_prob)
        )
        t = torch.where(corner, torch.ones_like(t), t)
        r = torch.where(corner, torch.zeros_like(r), r)
    return t, r


class MeanFlowTrainer:
    """Train a two-time `MeanFlowModel` with the improved-MeanFlow loss.

    EN: The model must expose `prediction` (`"x"` or `"u"`). Both variants use independent
    data/noise pairs; a coupling is rejected because the current `CouplingContext.model` is a
    `VelocityModel`, not a two-time MeanFlow model. Sampling reads the EMA and performs one
    forward pass. When `config.drift` is set, a separate group batch adds the two-time drift
    loss; the pMF batch keeps its per-sample `(t, r)` sampler.
    CN: 模型必须暴露 `prediction`（`"x"` 或 `"u"`）。两个变体都使用独立的数据/噪声配对；拒绝
    coupling，因为当前 `CouplingContext.model` 是 `VelocityModel`，不是两时间 MeanFlow 模型。
    采样读取 EMA 并执行一次前向。设置 `config.drift` 时，独立的组批次会加入两时间漂移损失；
    pMF 批次保留逐样本 `(t,r)` 采样器。
    """

    model: nn.Module
    flow_model: MeanFlowModel

    def __init__(
        self,
        model: nn.Module,
        config: MeanFlowTrainerConfig,
        *,
        field: DriftField | None = None,
        device: str = "auto",
    ) -> None:
        self.model = require_trainable(model, name="model")
        prediction = getattr(self.model, "prediction", None)
        if prediction != config.prediction:
            raise ValueError(
                "model.prediction and config.prediction must match; got "
                f"{prediction!r} and {config.prediction!r}"
            )
        if not isinstance(self.model, MeanFlowModel):
            raise TypeError("model must satisfy the MeanFlowModel protocol")
        self.flow_model = self.model
        self.config = config
        self.device = resolve_device(device)
        self.model.to(self.device)
        self.ema = EMA(self.model, config.ema_decay)
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        if config.drift is None:
            if field is not None:
                raise ValueError("a drift field requires config.drift")
            self.drift_field: DriftField | None = None
        else:
            self.drift_field = (
                field
                if field is not None
                else build_drift_field(config.drift.field_config)
            )
        self._step = 0
        self._dim = int(getattr(self.model, "dim", 0))
        self._last_loss = math.nan
        self._last_grad_norm = math.nan
        self._last_pmf_loss = math.nan
        self._last_drift_loss = math.nan
        self._last_drift_norm = math.nan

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
        """Train for `steps` new MeanFlow steps.

        EN: A coupling is rejected: MeanFlow uses independent `(x, epsilon)` pairs. The seed
        drives the data stream, the noise stream and the `(t,r)` stream separately.
        CN: 拒绝 coupling：MeanFlow 使用独立的 `(x, epsilon)` 配对。种子分别驱动数据流、噪声流和
        `(t,r)` 流。
        """
        if coupling is not None:
            raise ValueError(
                "MeanFlowTrainer uses independent data/noise pairs; pass coupling=None"
            )
        steps = int(steps)
        batch_size = int(batch_size)
        if steps < 0:
            raise ValueError(f"steps must be >= 0, got {steps}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self._check_device(device)
        self._dim = int(dataset.spec.dim)
        model_dim = getattr(self.model, "dim", None)
        if model_dim is not None and int(model_dim) != self._dim:
            raise ValueError(
                f"model dim {model_dim} does not match dataset dim {self._dim}"
            )
        dtype = module_dtype(self.model)
        rng = np.random.default_rng(int(seed))
        noise_generator = torch.Generator(device=self.device).manual_seed(int(seed))
        time_generator = torch.Generator(device=self.device).manual_seed(int(seed) + 1)
        drift_rng = np.random.default_rng(int(seed) + 2)
        drift_noise_generator = torch.Generator(device=self.device).manual_seed(int(seed) + 3)
        drift_time_generator = torch.Generator(device=self.device).manual_seed(int(seed) + 4)
        positive_rng = np.random.default_rng(int(seed) + 5)
        positive_noise_generator = torch.Generator(device=self.device).manual_seed(int(seed) + 6)
        history: list[TrainStats] = []
        if steps == 0:
            return self._result(history)

        for offset in range(steps):
            target_np = dataset.sample(batch_size, split="train", rng=rng)
            x = torch.as_tensor(target_np, dtype=dtype, device=self.device)
            if x.shape != (batch_size, self._dim):
                raise RuntimeError(
                    f"dataset returned {tuple(x.shape)}, expected ({batch_size}, {self._dim})"
                )
            epsilon = torch.randn(
                (batch_size, self._dim),
                generator=noise_generator,
                device=self.device,
                dtype=dtype,
            )
            t, r = sample_mean_flow_times(
                batch_size,
                config=self.config,
                generator=time_generator,
                device=self.device,
                dtype=dtype,
            )
            view_t = t[:, None]
            z = (1.0 - view_t) * x + view_t * epsilon
            v = epsilon - x
            pmf_loss = self._mean_flow_loss(z, r, t, v)
            loss = pmf_loss
            self._last_pmf_loss = finite_or_nan(pmf_loss.detach())
            self._last_drift_loss = 0.0
            self._last_drift_norm = math.nan
            drift_valid_fraction = 0.0
            drift_t_mean = math.nan
            drift_r_mean = math.nan
            drift_scale_mean = math.nan
            drift_weight = 0.0
            finished = self._step + offset + 1

            drift_config = self.config.drift
            if (
                drift_config is not None
                and drift_config.weight > 0.0
                and finished > drift_config.warmup_steps
            ):
                drift_field = self.drift_field
                if drift_field is None:
                    raise RuntimeError("drift config is set but no drift field was built")
                n_groups = drift_config.batch_size // drift_config.group_size
                drift_np = dataset.sample(
                    drift_config.batch_size, split="train", rng=drift_rng
                )
                drift_x = torch.as_tensor(
                    drift_np, dtype=dtype, device=self.device
                ).view(n_groups, drift_config.group_size, self._dim)
                drift_epsilon = torch.randn(
                    (n_groups, drift_config.group_size, self._dim),
                    generator=drift_noise_generator,
                    device=self.device,
                    dtype=dtype,
                )
                positive_np = dataset.sample(
                    n_groups * drift_config.positives,
                    split="train",
                    rng=positive_rng,
                )
                positive_x = torch.as_tensor(
                    positive_np, dtype=dtype, device=self.device
                ).view(n_groups, drift_config.positives, self._dim)
                positive_epsilon = torch.randn(
                    (n_groups, drift_config.positives, self._dim),
                    generator=positive_noise_generator,
                    device=self.device,
                    dtype=dtype,
                )
                times = sample_drift_times(
                    n_groups,
                    config=drift_config,
                    generator=drift_time_generator,
                    device=self.device,
                    dtype=dtype,
                )
                drift_loss, drift_diagnostics = two_time_drift_loss(
                    self.flow_model,
                    drift_field,
                    drift_config,
                    x=drift_x,
                    epsilon=drift_epsilon,
                    positive_x=positive_x,
                    positive_epsilon=positive_epsilon,
                    times=times,
                )
                drift_weight = float(drift_config.weight)
                loss = pmf_loss + drift_weight * drift_loss
                self._last_drift_loss = finite_or_nan(drift_loss.detach())
                self._last_drift_norm = drift_diagnostics.drift_norm
                drift_valid_fraction = drift_diagnostics.valid_fraction
                drift_t_mean = drift_diagnostics.t_mean
                drift_r_mean = drift_diagnostics.r_mean
                drift_scale_mean = drift_diagnostics.scale_mean

            self.optimiser.zero_grad(set_to_none=True)
            loss.backward()
            # Log the unclipped norm: the clip is a diagnostic knob, not part of the loss.
            grad_norm = total_grad_norm(self.model)
            if self.config.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), float(self.config.grad_clip)
                )
            self.optimiser.step()
            self.ema.update()
            self._last_loss = finite_or_nan(loss.detach())
            self._last_grad_norm = grad_norm
            if finished % self.config.log_every == 0 or offset == steps - 1:
                stats = TrainStats(
                    step=finished,
                    loss=self._last_loss,
                    lr=float(self.optimiser.param_groups[0]["lr"]),
                    grad_norm=grad_norm,
                    extra={
                        "batch": float(batch_size),
                        "t_mean": float(t.mean()),
                        "r_mean": float(r.mean()),
                        "r_equal_fraction": float((r == t).to(dtype).mean()),
                        "pmf_loss": self._last_pmf_loss,
                        "drift_loss": self._last_drift_loss,
                        "drift_norm": self._last_drift_norm,
                        "drift_weight": drift_weight,
                        "drift_valid_fraction": drift_valid_fraction,
                        "drift_t_mean": drift_t_mean,
                        "drift_r_mean": drift_r_mean,
                        "drift_scale_mean": drift_scale_mean,
                    },
                )
                history.append(stats)
                for hook in hooks:
                    hook(stats)
        self._step += steps
        return self._result(history)

    def _mean_flow_loss(
        self,
        z: Float[Tensor, "b d"],
        r: Float[Tensor, " b"],
        t: Float[Tensor, " b"],
        v: Float[Tensor, "b d"],
    ) -> Float[Tensor, ""]:
        """Compute `V` with a JVP and regress it to the instantaneous velocity."""
        prediction = self.config.prediction

        def u_fn(
            z_value: Float[Tensor, "b d"],
            r_value: Float[Tensor, " b"],
            t_value: Float[Tensor, " b"],
        ) -> Float[Tensor, "b d"]:
            output = self.model(z_value, r_value, t_value)
            if output.shape != z_value.shape:
                raise RuntimeError(
                    f"MeanFlow model returned {tuple(output.shape)}, expected "
                    f"{tuple(z_value.shape)}"
                )
            if prediction == "x":
                return (z_value - output) / t_value[:, None]
            return output

        v_inst = u_fn(z, t, t)
        jvp_result = torch.func.jvp(
            u_fn,
            (z, r, t),
            (
                v_inst.detach(),
                torch.zeros_like(r),
                torch.ones_like(t),
            ),
        )
        u = jvp_result[0]
        dudt = jvp_result[1]
        compound = u + (t - r)[:, None] * dudt.detach()
        return ((compound - v) ** 2).mean()

    def _check_device(self, device: str) -> bool:
        """Reject a device switch after construction."""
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
            metrics={
                "final_loss": self._last_loss,
                "grad_norm": self._last_grad_norm,
                "pmf_loss": self._last_pmf_loss,
                "drift_loss": self._last_drift_loss,
                "drift_norm": self._last_drift_norm,
            },
            history=tuple(history),
        )

    # ------------------------------------------------------------------ sample

    def sample(
        self,
        n: int,
        *,
        steps: int = 1,
        seed: int = 0,
        sampler: str = "one_step",
    ) -> Float[np.ndarray, "n d"]:
        """Generate `n` samples in one forward pass at `(r=0, t=1)`.

        EN: For x-prediction the network output is the image; for u-prediction the image is
        `epsilon - u` because `x = z - t u` at `t=1`.
        CN: x-prediction 时网络输出就是图像；u-prediction 时因为 `t=1` 处 `x=z-tu`，图像为
        `epsilon - u`。
        """
        if int(steps) != 1:
            raise ValueError(f"MeanFlowTrainer supports only steps=1, got {steps}")
        if sampler != "one_step":
            raise ValueError(
                f"MeanFlowTrainer supports only sampler='one_step', got {sampler!r}"
            )
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if self._dim < 1:
            raise RuntimeError("call fit before sample: the data dimension is unknown")
        model = self.ema.model
        dtype = module_dtype(model)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        r = torch.zeros((int(n),), device=self.device, dtype=dtype)
        t = torch.ones((int(n),), device=self.device, dtype=dtype)
        epsilon = torch.randn(
            (int(n), self._dim),
            generator=generator,
            device=self.device,
            dtype=dtype,
        )
        with torch.no_grad():
            output = model(epsilon, r, t)
            x = epsilon - output if self.config.prediction == "u" else output
        return x.detach().cpu().numpy()

    # ----------------------------------------------------------- checkpoint

    def save(self, directory: Path) -> None:
        """Persist model, optimiser, EMA and step."""
        save_checkpoint(
            directory,
            model=self.model,
            optimiser=self.optimiser,
            ema=self.ema,
            step=self._step,
            payload={"dim": self._dim, "prediction": self.config.prediction},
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
        if not isinstance(dim, int):
            raise ValueError(f"MeanFlow checkpoint payload has no int dim, got {dim!r}")
        prediction = state.payload.get("prediction")
        if prediction != self.config.prediction:
            raise ValueError(
                "checkpoint prediction does not match the trainer: "
                f"{prediction!r} vs {self.config.prediction!r}"
            )
        self._dim = dim
        self._step = state.step
