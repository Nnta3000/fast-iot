"""Shared contracts for the flow-matching library.

CN: 该模块只定义协议和轻量数据类；它不依赖 `iot`，也不实现任何训练逻辑。
EN: This module defines protocols and small data classes only. It does not import `iot` and does
not implement training logic. Every area (`data`, `models`, `couplings`, `trainers`, `metrics`)
implements one of these protocols; the experiment layer composes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import torch
from jaxtyping import Float

DATASET_KINDS = frozenset(
    {
        "two_moons",
        "eight_gaussians",
        "checkerboard4",
        "gaussian_mixture",
        "swiss_roll",
        "cifar10",
        "mnist",
    }
)
DatasetKind = str
Split = Literal["train", "eval"]
SAMPLERS = frozenset({"euler", "rk4"})
SamplerName = str


@dataclass(frozen=True)
class DatasetSpec:
    """A dataset arm: everything that identifies a target distribution.

    CN: 数据集“臂”是一个 spec，而不是一个类。新增一个 toy 只应增加一个 kind。
    EN: A dataset arm is a spec, not a class. Adding a toy should add one `kind`.
    """

    kind: DatasetKind
    dim: int = 2
    n_train: int = 8192
    n_eval: int = 4096
    seed: int = 0
    noise: float = 0.0
    modes: int = 8
    root: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in DATASET_KINDS:
            raise ValueError(f"unknown dataset kind {self.kind!r}; known: {sorted(DATASET_KINDS)}")
        if self.dim < 1:
            raise ValueError(f"dim must be >= 1, got {self.dim}")
        if self.n_train < 1 or self.n_eval < 1:
            raise ValueError("n_train and n_eval must be positive")
        if self.noise < 0:
            raise ValueError(f"noise must be >= 0, got {self.noise}")
        if self.modes < 1:
            raise ValueError(f"modes must be >= 1, got {self.modes}")
        if self.kind in ("cifar10", "mnist") and self.root is None:
            raise ValueError(
                f"{self.kind} requires an explicit root (the dataset is never downloaded implicitly)"
            )


@runtime_checkable
class Dataset(Protocol):
    """A target distribution that can draw train and evaluation samples."""

    spec: DatasetSpec

    def sample(
        self,
        n: int,
        *,
        split: Split,
        rng: np.random.Generator,
    ) -> Float[np.ndarray, "n d"]:
        """Draw `n` points from the requested split."""
        ...


@runtime_checkable
class VelocityModel(Protocol):
    """A time-dependent velocity field `v(x, t)`."""

    def __call__(
        self,
        x: Float[torch.Tensor, "b d"],
        t: Float[torch.Tensor, "b"],
    ) -> Float[torch.Tensor, "b d"]:
        ...


MeanFlowPrediction = Literal["x", "u"]


@runtime_checkable
class MeanFlowModel(Protocol):
    """A two-time MeanFlow model `(z_t, r, t) -> x` or `-> u`.

    EN: `prediction="x"` is the pixel-MeanFlow parameterization: the network outputs a
    denoised-image-like field on the data manifold. `prediction="u"` is the improved-MeanFlow
    baseline that outputs the average velocity directly. The two-time signature is deliberately
    separate from `VelocityModel`.
    CN: `prediction="x"` 是 pixel MeanFlow 参数化：网络输出近似去噪图像，位于数据流形附近；
    `prediction="u"` 是直接输出平均速度的 iMF 基线。两时间签名与 `VelocityModel` 明确分开。
    """

    prediction: MeanFlowPrediction

    def __call__(
        self,
        z: Float[torch.Tensor, "b d"],
        r: Float[torch.Tensor, " b"],
        t: Float[torch.Tensor, " b"],
    ) -> Float[torch.Tensor, "b d"]:
        ...


@dataclass(frozen=True)
class PairBatch:
    """The pairs a coupling selected for one training step.

    CN: `weights` 用于 mac_topk 一类加权目标；`info` 只放标量诊断，不放模型。
    EN: `weights` is for weighted objectives such as mac_topk; `info` holds scalar diagnostics,
    never models or arrays.
    """

    x0: Float[torch.Tensor, "b d"]
    x1: Float[torch.Tensor, "b d"]
    weights: Float[torch.Tensor, "b"] | None = None
    info: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.x0.shape != self.x1.shape:
            raise ValueError(f"x0 and x1 must have the same shape, got {tuple(self.x0.shape)} and {tuple(self.x1.shape)}")
        if self.weights is not None and self.weights.shape != (self.x0.shape[0],):
            raise ValueError("weights must have shape (b,)")


@dataclass(frozen=True)
class CouplingContext:
    """Everything a coupling may read.

    CN: 耦合只看池、模型（训练时为 EMA）、步数和随机数；它不拥有优化器。
    EN: A coupling sees the pools, the model (the EMA during training), the step and the RNG; it
    never owns an optimiser.
    """

    x0_pool: Float[torch.Tensor, "n d"]
    x1_pool: Float[torch.Tensor, "n d"]
    model: VelocityModel | None
    step: int
    rng: np.random.Generator
    device: torch.device


@runtime_checkable
class Coupling(Protocol):
    """Select `batch_size` pairs from the two pools."""

    name: str

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        ...


@runtime_checkable
class Metric(Protocol):
    """A scalar computed from generated and reference samples."""

    name: str

    def __call__(
        self,
        generated: Float[np.ndarray, "n d"],
        reference: Float[np.ndarray, "m d"],
    ) -> float:
        ...


@dataclass(frozen=True)
class TrainStats:
    """One logged training step."""

    step: int
    loss: float
    lr: float
    grad_norm: float
    extra: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainResult:
    """The result of a fit, sufficient to write a RunRecord."""

    steps: int
    final_loss: float
    metrics: Mapping[str, float]
    history: Sequence[TrainStats] = field(default_factory=tuple)


@runtime_checkable
class TrainHook(Protocol):
    """A callback called once per logged step."""

    def __call__(self, stats: TrainStats) -> None:
        ...


@runtime_checkable
class Generator(Protocol):
    """A one-step generator `epsilon -> x`.

    EN: Unlike `VelocityModel`, a generator has no time argument and performs no integration.
    CN: 与 `VelocityModel` 不同，生成器没有时间参数，也不做积分。
    """

    def __call__(
        self,
        epsilon: Float[torch.Tensor, "b d"],
    ) -> Float[torch.Tensor, "b d"]:
        ...


@runtime_checkable
class FeatureExtractor(Protocol):
    """Map generated or real samples to one or more feature tensors.

    EN: Drifting computes one loss per feature (scale/location); returning a tuple keeps that
    structure open without changing the trainer. The identity extractor returns one tensor.
    CN: drifting 对每个特征（尺度/位置）计算一个损失；返回元组保留该结构。identity 提取器返回一个张量。
    """

    def __call__(
        self,
        x: Float[torch.Tensor, "b d"],
    ) -> Sequence[Float[torch.Tensor, "b features"]]:
        ...


@runtime_checkable
class Trainer(Protocol):
    """General trainer contract shared by flow matching and drifting.

    EN: `fit` receives a coupling only for pair-based trainers; a one-step trainer ignores it
    (or rejects it). `sample` has a generic NFE/sampler budget; a one-step trainer accepts only
    `steps=1, sampler="one_step"`.
    CN: 基于配对的训练器才需要 coupling；一步训练器忽略或拒绝它。`sample` 的 NFE/sampler
    是通用预算；一步训练器只接受 `steps=1, sampler="one_step"`。
    """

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
        ...

    def sample(
        self,
        n: int,
        *,
        steps: int = 1,
        seed: int = 0,
        sampler: SamplerName = "one_step",
    ) -> Float[np.ndarray, "n d"]:
        ...

    def save(self, directory: Path) -> None:
        """Persist model, optimiser, EMA and step count."""
        ...

    def load(self, directory: Path) -> None:
        """Restore the state written by `save`."""
        ...


@runtime_checkable
class FlowMatchingTrainer(Trainer, Protocol):
    """Marker for a flow-matching trainer: coupling-based, Euler/RK4 sampling.

    EN: The FM implementation still satisfies the general `fit`/`sample` signatures; this
    protocol exists so an experiment can state the semantic requirement without adding a
    second set of methods.
    CN: FM 实现仍满足通用 `fit`/`sample`；该协议只表达语义要求，不增加第二套方法。
    """


# A trainer factory takes a model and returns a trainer; the experiment layer owns the registry.
TrainerFactory = Callable[..., Trainer]
