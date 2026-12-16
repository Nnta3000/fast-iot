"""Datasets for flow-matching experiments.

EN: `ToyDataset` covers five synthetic targets, `CIFAR10Dataset` reads an explicit local
CIFAR-10 root, and `MNISTDataset` reads an explicit local MNIST root. `build_dataset` is the
registry the experiment layer calls: the arm's `contracts.DatasetSpec` selects the implementation
by `kind`, and an unknown kind raises a `ValueError` that lists every known kind. All classes
satisfy `contracts.Dataset`.

CN: `ToyDataset` 覆盖五个合成目标，`CIFAR10Dataset` 读取显式的本地 CIFAR-10 根目录，
    `MNISTDataset` 读取显式的本地 MNIST 根目录。`build_dataset` 是实验层调用的注册表：臂的
    `contracts.DatasetSpec` 用 `kind` 选择实现，未知 kind 抛出列出所有已知 kind 的
    `ValueError`。所有类都满足 `contracts.Dataset`。
"""

from __future__ import annotations

from collections.abc import Callable

from ..contracts import Dataset, DatasetSpec
from .cifar import CIFAR10Dataset
from .mnist import MNISTDataset
from .toys import ToyDataset

__all__ = [
    "CIFAR10Dataset",
    "MNISTDataset",
    "Dataset",
    "DatasetSpec",
    "ToyDataset",
    "build_dataset",
]

DatasetFactory = Callable[[DatasetSpec], Dataset]

_REGISTRY: dict[str, DatasetFactory] = {
    "two_moons": ToyDataset,
    "eight_gaussians": ToyDataset,
    "checkerboard4": ToyDataset,
    "gaussian_mixture": ToyDataset,
    "swiss_roll": ToyDataset,
    "cifar10": CIFAR10Dataset,
    "mnist": MNISTDataset,
}


def build_dataset(spec: DatasetSpec) -> Dataset:
    """Build the dataset selected by `spec.kind`.

    EN: The registry is the only dispatch point; adding a dataset means adding one entry, not a
    branch in the experiment layer. The returned object is ready for `sample(n, split=..., rng=...)`.

    CN: 注册表是唯一的分发点；新增数据集只需增加一个条目，而不是在实验层加分支。返回对象可直接
    调用 `sample(n, split=..., rng=...)`。
    """
    factory = _REGISTRY.get(spec.kind)
    if factory is None:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown dataset kind {spec.kind!r}; known kinds: {known}")
    return factory(spec)
