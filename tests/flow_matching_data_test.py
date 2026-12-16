"""Unit tests for the flow-matching datasets.

EN: Covers the shipped toy targets (shape, dtype, finiteness, determinism, split streams, mode
counts and support), the `build_dataset` registry, and the CIFAR-10 validation errors. The CIFAR
tests never need real data: they assert the fail-early messages for a missing root, a missing
`cifar-10-batches-py/` directory and a wrong `dim`.

CN: 覆盖内置玩具目标（形状、dtype、有限性、确定性、split 随机流、模态数与支撑集）、
    `build_dataset` 注册表，以及 CIFAR-10 的校验错误。CIFAR 测试不需要真实数据：只断言根目录缺失、
    `cifar-10-batches-py/` 目录缺失与 `dim` 错误时的尽早失败信息。
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from flow_matching.contracts import DatasetKind, DatasetSpec, Split
from flow_matching.data import CIFAR10Dataset, MNISTDataset, ToyDataset, build_dataset
from flow_matching.data.toys import TOY_KINDS, mode_centres

_SHAPE_CASES: tuple[tuple[DatasetKind, int], ...] = (
    ("two_moons", 2),
    ("eight_gaussians", 2),
    ("checkerboard4", 2),
    ("gaussian_mixture", 2),
    ("gaussian_mixture", 3),
    ("gaussian_mixture", 8),
    ("swiss_roll", 2),
    ("swiss_roll", 8),
    ("swiss_roll", 512),
)


@pytest.mark.parametrize(("kind", "dim"), _SHAPE_CASES)
def test_toy_shape_dtype_finiteness_and_range(kind: DatasetKind, dim: int) -> None:
    """Every toy returns `(257, dim)` float64, finite and bounded."""
    dataset = ToyDataset(DatasetSpec(kind=kind, dim=dim))
    points = dataset.sample(257, split="train", rng=np.random.default_rng(0))

    assert points.shape == (257, dim)
    assert points.dtype == np.float64
    assert np.isfinite(points).all()
    assert np.abs(points).max() < 10.0


@pytest.mark.parametrize("kind", TOY_KINDS)
def test_toy_is_deterministic_for_the_same_generator_state(kind: DatasetKind) -> None:
    """Two fresh generators with the same seed produce identical train samples."""
    spec = DatasetSpec(kind=kind)
    first = ToyDataset(spec).sample(128, split="train", rng=np.random.default_rng(11))
    second = ToyDataset(spec).sample(128, split="train", rng=np.random.default_rng(11))

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("kind", TOY_KINDS)
def test_split_selects_an_independent_stream(kind: DatasetKind) -> None:
    """The train and eval splits must not return the same points for the same generator seed."""
    dataset = ToyDataset(DatasetSpec(kind=kind))
    train = dataset.sample(128, split="train", rng=np.random.default_rng(5))
    evaluation = dataset.sample(128, split="eval", rng=np.random.default_rng(5))

    assert train.shape == evaluation.shape
    assert not np.array_equal(train, evaluation)


def test_checkerboard4_support_is_the_black_squares() -> None:
    """All checkerboard points fall inside the eight black unit squares of [-2, 2]^2."""
    dataset = ToyDataset(DatasetSpec(kind="checkerboard4"))
    points = dataset.sample(2048, split="train", rng=np.random.default_rng(2))

    assert np.all(points >= -2.0)
    assert np.all(points < 2.0)
    cells = np.floor(points + 2.0).astype(np.int64)
    assert np.all(cells >= 0)
    assert np.all(cells <= 3)
    assert np.all((cells[:, 0] + cells[:, 1]) % 2 == 0)


@pytest.mark.parametrize(
    ("kind", "dim", "modes"),
    [
        ("eight_gaussians", 2, 8),
        ("gaussian_mixture", 2, 5),
        ("gaussian_mixture", 8, 8),
    ],
)
def test_mixture_mode_count_by_nearest_centre(
    kind: DatasetKind,
    dim: int,
    modes: int,
) -> None:
    """Every configured mode is visited, with roughly equal weight, and points sit near a centre."""
    dataset = ToyDataset(DatasetSpec(kind=kind, dim=dim, modes=modes))
    points = dataset.sample(5000, split="train", rng=np.random.default_rng(3))
    centres = mode_centres(dim, modes=modes)

    squared = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1)
    nearest = squared.argmin(axis=1)
    distance = np.sqrt(squared[np.arange(points.shape[0]), nearest])

    counts = np.bincount(nearest, minlength=modes)
    assert np.unique(nearest).size == modes
    expected = points.shape[0] / modes
    assert np.all(counts > 0.8 * expected)
    assert np.all(counts < 1.2 * expected)
    assert float(distance.max()) < 1.0


def test_high_dimensional_mode_centres_are_orthonormal() -> None:
    """The d > 2 mixture uses `modes` orthogonal directions scaled to radius 2."""
    centres = mode_centres(8, modes=8)
    gram = centres @ centres.T
    np.testing.assert_allclose(gram, 4.0 * np.eye(8), atol=1.0e-10)


def test_gaussian_mixture_supports_more_modes_than_dimensions() -> None:
    """`spec.modes` is honoured even when an orthonormal basis cannot exist."""
    modes = 5
    dataset = ToyDataset(DatasetSpec(kind="gaussian_mixture", dim=3, modes=modes))
    points = dataset.sample(5000, split="train", rng=np.random.default_rng(3))
    centres = mode_centres(3, modes=modes)

    np.testing.assert_allclose(np.linalg.norm(centres, axis=1), 2.0, atol=1.0e-12)
    squared = ((points[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1)
    nearest = squared.argmin(axis=1)
    counts = np.bincount(nearest, minlength=modes)

    assert np.unique(nearest).size == modes
    expected = points.shape[0] / modes
    assert np.all(counts > 0.5 * expected)
    assert np.all(counts < 1.5 * expected)


def _pairwise_squared(points: np.ndarray) -> np.ndarray:
    """EN: pairwise squared distances. CN: 两两平方距离。"""
    differences = points[:, None, :] - points[None, :, :]
    return (differences**2).sum(axis=-1)


def test_swiss_roll_projection_preserves_intrinsic_distances() -> None:
    """EN: the fixed orthonormal projection preserves all pairwise distances.
    CN: 固定正交投影保持所有两两距离。"""
    data_2d = ToyDataset(DatasetSpec(kind="swiss_roll", dim=2, seed=0)).sample(
        96, split="train", rng=np.random.default_rng(12)
    )
    data_512 = ToyDataset(DatasetSpec(kind="swiss_roll", dim=512, seed=0)).sample(
        96, split="train", rng=np.random.default_rng(12)
    )
    np.testing.assert_allclose(
        _pairwise_squared(data_2d), _pairwise_squared(data_512), atol=1e-10
    )


def test_swiss_roll_is_rank_two_in_its_ambient_space() -> None:
    """EN: the 512-D Swiss roll has a two-dimensional support.
    CN: 512 维 Swiss roll 的支撑是二维的。"""
    points = ToyDataset(DatasetSpec(kind="swiss_roll", dim=512, seed=0)).sample(
        512, split="train", rng=np.random.default_rng(13)
    )
    centred = points - points.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centred, compute_uv=False)
    assert float(singular[2:].max()) < 1e-10


def test_swiss_roll_requires_at_least_two_dimensions() -> None:
    """EN: a 1-D ambient space cannot contain a Swiss roll.
    CN: 一维环境空间不能容纳 Swiss roll。"""
    with pytest.raises(ValueError, match="swiss_roll"):
        ToyDataset(DatasetSpec(kind="swiss_roll", dim=1))


def test_noise_is_additive_gaussian_jitter() -> None:
    """`spec.noise` adds isotropic Gaussian noise after the unchanged base target."""
    clean = ToyDataset(DatasetSpec(kind="checkerboard4", noise=0.0)).sample(
        4096, split="train", rng=np.random.default_rng(4)
    )
    noisy = ToyDataset(DatasetSpec(kind="checkerboard4", noise=0.25)).sample(
        4096, split="train", rng=np.random.default_rng(4)
    )
    delta = noisy - clean

    assert np.isfinite(delta).all()
    assert float(np.std(delta)) == pytest.approx(0.25, rel=0.05)


def test_toy_rejects_a_non_toy_kind() -> None:
    """`ToyDataset` must not silently accept the CIFAR kind."""
    spec = DatasetSpec(kind="cifar10", dim=3072, root="/nonexistent/cifar10")
    with pytest.raises(ValueError, match="ToyDataset"):
        ToyDataset(spec)


def test_toy_rejects_a_two_dimensional_kind_with_another_dim() -> None:
    """`two_moons`, `eight_gaussians` and `checkerboard4` are strictly two-dimensional."""
    with pytest.raises(ValueError, match="two-dimensional"):
        ToyDataset(DatasetSpec(kind="two_moons", dim=3))


def test_sample_rejects_an_unknown_split() -> None:
    """An unknown split is a configuration error, not a silently reused stream."""
    dataset = ToyDataset(DatasetSpec(kind="two_moons"))
    with pytest.raises(ValueError, match="split"):
        dataset.sample(
            8,
            split=cast(Split, "validation"),
            rng=np.random.default_rng(0),
        )


@pytest.mark.parametrize("kind", TOY_KINDS)
def test_build_dataset_returns_the_toy_registry_entry(kind: DatasetKind) -> None:
    """Every toy kind is registered and returns a `contracts.Dataset`."""
    dataset = build_dataset(DatasetSpec(kind=kind))
    assert dataset.sample(4, split="train", rng=np.random.default_rng(0)).shape == (4, 2)
    assert dataset.spec.kind == kind


def test_build_dataset_lists_known_kinds_for_an_unknown_kind() -> None:
    """The registry error names every registered kind, including cifar10."""
    with pytest.raises(ValueError, match="unknown dataset kind") as error:
        DatasetSpec(kind=cast(DatasetKind, "not_a_dataset"))

    message = str(error.value)
    for kind in (*TOY_KINDS, "cifar10", "mnist"):
        assert kind in message


def test_cifar_spec_requires_an_explicit_root() -> None:
    """The contract itself rejects a CIFAR spec without a root."""
    with pytest.raises(ValueError, match="root"):
        DatasetSpec(kind="cifar10", dim=3072)


def test_cifar_missing_root_raises_a_clear_error(tmp_path: Path) -> None:
    """A nonexistent root fails at construction with `FileNotFoundError`."""
    spec = DatasetSpec(kind="cifar10", dim=3072, root=str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        CIFAR10Dataset(spec)


def test_cifar_root_without_the_batches_folder_raises(tmp_path: Path) -> None:
    """An existing root without `cifar-10-batches-py/` fails before any torchvision import."""
    spec = DatasetSpec(kind="cifar10", dim=3072, root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="cifar-10-batches-py"):
        CIFAR10Dataset(spec)


def test_cifar_root_with_missing_batch_files_raises(tmp_path: Path) -> None:
    """A partially prepared root is rejected at construction, naming the missing files."""
    (tmp_path / "cifar-10-batches-py").mkdir()
    spec = DatasetSpec(kind="cifar10", dim=3072, root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="data_batch_1"):
        CIFAR10Dataset(spec)


def test_cifar_requires_dim_3072(tmp_path: Path) -> None:
    """The flattened CIFAR image has 3072 coordinates; another dim is a config error."""
    spec = DatasetSpec(kind="cifar10", dim=2, root=str(tmp_path))
    with pytest.raises(ValueError, match="3072"):
        CIFAR10Dataset(spec)


def test_build_dataset_dispatches_cifar_to_its_validator(tmp_path: Path) -> None:
    """`build_dataset` routes cifar10 to `CIFAR10Dataset` (which then rejects the empty root)."""
    spec = DatasetSpec(kind="cifar10", dim=3072, root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="cifar-10-batches-py"):
        build_dataset(spec)


def _write_idx_images(path: Path, images: np.ndarray) -> None:
    """EN: write a tiny uncompressed MNIST image IDX file. CN: 写一个极小的未压缩 MNIST 图像 IDX 文件。"""
    array = np.asarray(images, dtype=np.uint8)
    header = struct.pack(">IIII", 2051, array.shape[0], array.shape[1], array.shape[2])
    path.write_bytes(header + array.tobytes())


def _write_idx_labels(path: Path, labels: np.ndarray) -> None:
    """EN: write a tiny uncompressed MNIST label IDX file. CN: 写一个极小的未压缩 MNIST 标签 IDX 文件。"""
    array = np.asarray(labels, dtype=np.uint8)
    header = struct.pack(">II", 2049, array.shape[0])
    path.write_bytes(header + array.tobytes())


def _write_fake_mnist(root: Path) -> None:
    """EN: create four tiny 28x28 images per split for loader tests. CN: 为加载器测试创建每个 split 的四张 28x28 图像。"""
    raw = root / "MNIST" / "raw"
    raw.mkdir(parents=True)
    train_images = np.zeros((4, 28, 28), dtype=np.uint8)
    train_images[0, 0, 0] = 0
    train_images[1, 0, 0] = 255
    train_images[2, 0, 0] = 128
    train_images[3, 0, 0] = 64
    test_images = train_images.copy()
    test_images[0, 0, 0] = 32
    _write_idx_images(raw / "train-images-idx3-ubyte", train_images)
    _write_idx_labels(raw / "train-labels-idx1-ubyte", np.arange(4, dtype=np.uint8))
    _write_idx_images(raw / "t10k-images-idx3-ubyte", test_images)
    _write_idx_labels(raw / "t10k-labels-idx1-ubyte", np.arange(4, 8, dtype=np.uint8))


def test_mnist_spec_requires_an_explicit_root() -> None:
    """EN: the contract rejects an MNIST spec without a root. CN: 契约拒绝没有 root 的 MNIST spec。"""
    with pytest.raises(ValueError, match="root"):
        DatasetSpec(kind="mnist", dim=784)


def test_mnist_missing_root_raises_a_clear_error(tmp_path: Path) -> None:
    """EN: a nonexistent root fails early. CN: 不存在的根目录尽早失败。"""
    spec = DatasetSpec(kind="mnist", dim=784, root=str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        MNISTDataset(spec)


def test_mnist_root_without_raw_folder_raises(tmp_path: Path) -> None:
    """EN: an existing root without `MNIST/raw/` fails early. CN: 缺少 `MNIST/raw/` 的根目录尽早失败。"""
    spec = DatasetSpec(kind="mnist", dim=784, root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="MNIST/raw"):
        MNISTDataset(spec)


def test_mnist_root_with_missing_files_raises(tmp_path: Path) -> None:
    """EN: an incomplete raw folder names the missing IDX file. CN: 不完整的 raw 目录报告缺失的 IDX 文件。"""
    (tmp_path / "MNIST" / "raw").mkdir(parents=True)
    spec = DatasetSpec(kind="mnist", dim=784, root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="train-images-idx3-ubyte"):
        MNISTDataset(spec)


def test_mnist_requires_dim_784(tmp_path: Path) -> None:
    """EN: flattened MNIST has 784 coordinates; another dim is a config error. CN: 展平 MNIST 为 784 维，其它 dim 是配置错误。"""
    spec = DatasetSpec(kind="mnist", dim=2, root=str(tmp_path))
    with pytest.raises(ValueError, match="784"):
        MNISTDataset(spec)


def test_mnist_loads_raw_files_and_normalizes_pixels(tmp_path: Path) -> None:
    """EN: the loader reads raw IDX files, flattens, normalizes to [-1,1], and is deterministic.
    CN: 加载器读取原始 IDX、展平、归一化到 [-1,1]，并且可复现。"""
    _write_fake_mnist(tmp_path)
    dataset = MNISTDataset(DatasetSpec(kind="mnist", dim=784, root=str(tmp_path)))
    first = dataset.sample(4, split="train", rng=np.random.default_rng(0))
    second = dataset.sample(4, split="train", rng=np.random.default_rng(0))
    assert first.shape == (4, 784)
    assert first.dtype == np.float32
    np.testing.assert_array_equal(first, second)
    assert float(first.min()) >= -1.0
    assert float(first.max()) <= 1.0
    expected_values = (
        np.asarray([0, 255, 128, 64], dtype=np.float32) / np.float32(127.5)
        - np.float32(1.0)
    )
    np.testing.assert_allclose(np.sort(first[:, 0]), np.sort(expected_values), atol=1e-6)
    evaluation = dataset.sample(4, split="eval", rng=np.random.default_rng(0))
    assert evaluation.shape == (4, 784)
    assert not np.array_equal(first, evaluation)


def test_build_dataset_dispatches_mnist_to_its_validator(tmp_path: Path) -> None:
    """EN: `build_dataset` routes mnist to `MNISTDataset`. CN: `build_dataset` 将 mnist 路由到 `MNISTDataset`。"""
    spec = DatasetSpec(kind="mnist", dim=784, root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="MNIST/raw"):
        build_dataset(spec)
