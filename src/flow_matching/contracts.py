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
    {"two_moons", "eight_gaussians", "checkerboard4", "gaussian_mixture", "cifar10"}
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
        if self.kind == "cifar10" and self.root is None:
            raise ValueError("cifar10 requires an explicit root (the dataset is never downloaded implicitly)")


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
class Trainer(Protocol):
    """Owns the model, the optimiser, the EMA and the sampling loop."""

    model: VelocityModel

    def fit(
        self,
        dataset: Dataset,
        coupling: Coupling,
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
        steps: int = 50,
        seed: int = 0,
        sampler: SamplerName = "euler",
    ) -> Float[np.ndarray, "n d"]:
        ...

    def save(self, directory: Path) -> None:
        """Persist model, optimiser, EMA and step count."""
        ...

    def load(self, directory: Path) -> None:
        """Restore the state written by `save`."""
        ...


# A trainer factory takes a model and returns a trainer; the experiment layer owns the registry.
TrainerFactory = Callable[..., Trainer]
