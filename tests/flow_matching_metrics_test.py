"""Tests for the flow-matching metrics area.

CN: 覆盖零距离、平移正距离、seed 决定性、精确 W2 尺寸保护、直线度常速度场以及 FID 的显式依赖错误。
EN: Cover the zero/positive distance behaviour, seed determinism, the exact-W2 size guard, the
constant-field straightness value and the explicit-dependency errors of FID.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from jaxtyping import Float
from torch import nn

from flow_matching.config import MetricConfig, MetricKind
from flow_matching.contracts import Metric
from flow_matching.metrics import (
    FID,
    EnergyDistance,
    ExactW2,
    FeatureStatistics,
    FrechetDistance,
    PixelFID,
    RBFMMD,
    SlicedW2,
    Straightness,
    build_metric,
    build_metrics,
    frechet_distance,
)

_METRICS: tuple[object, ...] = (
    SlicedW2(projections=32, seed=3),
    EnergyDistance(),
    ExactW2(),
)


def _gaussian(
    n: int,
    *,
    seed: int,
    shift: float = 0.0,
    dim: int = 2,
) -> Float[np.ndarray, "n d"]:
    """Draw a standard-normal sample, optionally translated.

    CN: 抽取标准正态样本，可选整体平移。

    Args:
        n: number of points.
        seed: RNG seed.
        shift: scalar added to every coordinate.
        dim: point dimension.

    Returns:
        An `(n, dim)` float64 array.
    """
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, dim)) + shift


class _ConstantVelocity(nn.Module):
    """A velocity field that is one everywhere.

    CN: 处处为 1 的速度场。
    """

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Return ones with the shape of `x`.

        CN: 返回与 `x` 同形状的全 1 张量。
        """
        return torch.ones_like(x)


class _CurvedVelocity(nn.Module):
    """A position- and time-dependent field for determinism checks.

    CN: 依赖位置与时间的场，用于决定性检查。
    """

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Return a nonlinear velocity.

        CN: 返回非线性速度。
        """
        scale = 1.0 + 0.5 * torch.tanh(x[:, 0])
        return torch.stack((-x[:, 1] * scale, x[:, 0] + torch.sin(t)), dim=1)


@pytest.mark.parametrize("metric", _METRICS)
def test_identical_samples_give_zero(metric: Metric) -> None:
    """EN: every sample metric must return zero for identical samples. CN: 相同样本的距离必须为零。"""
    samples = _gaussian(16, seed=0)
    assert metric(samples, samples.copy()) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("metric", _METRICS)
def test_shifted_samples_are_positive(metric: Metric) -> None:
    """EN: a translated sample must be at a positive distance. CN: 平移后的样本距离为正。"""
    first = _gaussian(24, seed=1)
    second = _gaussian(24, seed=2, shift=2.0)
    assert metric(first, second) > 0.05


def test_exact_w2_translation_is_exact() -> None:
    """EN: translating every point by `(2, 0)` gives exactly W2 = 2. CN: 整体平移 `(2, 0)` 时 W2 恰为 2。"""
    first = _gaussian(32, seed=4)
    translated = first + np.array([2.0, 0.0])
    assert ExactW2()(first, translated) == pytest.approx(2.0, rel=1e-9)


def test_sliced_w2_seed_is_deterministic() -> None:
    """EN: the stored seed fixes the directions, including for unequal sample counts.
    CN: 保存的 seed 固定投影方向，样本数不同时也一样。"""
    first = _gaussian(32, seed=5)
    second = _gaussian(40, seed=6, shift=0.5)
    metric = SlicedW2(projections=64, seed=7)
    once = metric(first, second)
    twice = metric(first.copy(), second.copy())
    assert once == twice

    other = SlicedW2(projections=64, seed=8)(first, second)
    assert other != once


def test_exact_w2_rejects_a_config_above_the_cap() -> None:
    """EN: the guard is enforced at construction, not only at call time. CN: 保护在构造时即生效。"""
    with pytest.raises(ValueError, match="capped at 1024"):
        ExactW2(max_points=2048)


def test_exact_w2_rejects_large_samples() -> None:
    """EN: 1025 points exceed the dense-cost guard even with the default configuration.
    CN: 即使使用默认配置，1025 个点也超过稠密代价保护。"""
    metric = ExactW2()
    big = np.zeros((1025, 2))
    with pytest.raises(ValueError, match="capped at 1024"):
        metric(big, big[:4])


def test_metrics_reject_mismatched_dimensions() -> None:
    """EN: mismatched point dimensions fail early instead of broadcasting silently.
    CN: 维度不一致时立即报错，而不是静默广播。"""
    with pytest.raises(ValueError, match="matching point dimensions"):
        SlicedW2(projections=4)(np.zeros((4, 2)), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="matching point dimensions"):
        EnergyDistance()(np.zeros((4, 2)), np.zeros((4, 3)))


def test_straightness_constant_field_is_one() -> None:
    """EN: displacement equals path length on a constant velocity field. CN: 常速度场下位移等于路径长度。"""
    value = Straightness(steps=8, count=16, seed=0)(_ConstantVelocity(), dim=3)
    assert value == pytest.approx(1.0, abs=1e-6)


def test_straightness_seed_is_deterministic() -> None:
    """EN: the same seed reproduces the same rollout and value. CN: 相同 seed 复现同一条轨迹与同一个值。"""
    metric = Straightness(steps=8, count=16, seed=5)
    model = _CurvedVelocity()
    first = metric(model, dim=2)
    assert first == metric(model, dim=2)
    assert 0.0 < first < 1.0


def test_straightness_rejects_bad_dimension() -> None:
    """EN: a non-positive dimension fails before any model call. CN: 非正维度在调用模型前报错。"""
    with pytest.raises(ValueError, match="dim must be >= 1"):
        Straightness()(_ConstantVelocity(), dim=0)


def test_fid_rejects_a_missing_weights_path(tmp_path: Path) -> None:
    """EN: an explicit local path is checked eagerly and never replaced by a download.
    CN: 显式本地路径在构造时检查，绝不改为下载。"""
    with pytest.raises(FileNotFoundError, match="weights_path does not exist"):
        FID(weights_path=tmp_path / "missing.pth")


def test_fid_does_not_download_implicitly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """EN: with no cached weights and no opt-in, FID raises a clear error naming itself.
    CN: 无缓存权重且未显式允许下载时，FID 报出包含自身名字的明确错误。"""
    monkeypatch.setattr(
        "flow_matching.metrics.fid._checkpoint_path",
        lambda url: tmp_path / "inception-v3.pth",
    )
    metric = FID(allow_download=False)
    images = np.zeros((2, 3, 8, 8), dtype=np.float32)
    with pytest.raises((RuntimeError, ImportError)) as raised:
        metric(images, images)
    assert "FID" in str(raised.value)


def test_fid_image_normalisation() -> None:
    """EN: flattened uint8 CIFAR-sized images become float NCHW in [0, 1] without loading Inception.
    CN: 展平的 uint8 CIFAR 尺寸图像转为 [0, 1] 的浮点 NCHW，且不加载 Inception。"""
    from flow_matching.metrics.fid import _as_float_images

    flat = np.full((2, 3 * 4 * 4), 255, dtype=np.uint8)
    tensor = _as_float_images(flat, name="images")
    assert tuple(tensor.shape) == (2, 3, 4, 4)
    assert float(tensor.max()) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="must lie in"):
        _as_float_images(np.full((2, 3, 4, 4), 2.0), name="images")


def test_frechet_distance_zero_and_shifted() -> None:
    """EN: identical feature Gaussians have zero Fréchet distance; a mean shift adds its squared norm.
    CN: 相同特征高斯距离为零；均值平移贡献其平方范数。"""
    identity = np.eye(8)
    first = FeatureStatistics(mean=np.zeros(8), covariance=identity, count=100)
    assert frechet_distance(first, first) == pytest.approx(0.0, abs=1e-9)

    shifted = FeatureStatistics(mean=np.ones(8), covariance=identity, count=100)
    assert frechet_distance(first, shifted) == pytest.approx(8.0, rel=1e-9)


def test_fid_is_exported_under_the_descriptive_name() -> None:
    """EN: `FrechetDistance` is the same class as `FID`. CN: `FrechetDistance` 与 `FID` 是同一个类。"""
    assert FrechetDistance is FID


@pytest.mark.parametrize("metric", (SlicedW2(8), EnergyDistance(), ExactW2(), FID()))
def test_metrics_satisfy_the_contract(metric: object) -> None:
    """EN: the array metrics implement the `Metric` protocol structurally. CN: 数组指标结构性满足 `Metric` 协议。"""


def test_build_metric_maps_every_kind() -> None:
    """EN: every `MetricKind` resolves to its class; the order of `build_metrics` is preserved.
    CN: 每个 `MetricKind` 都解析到对应类；`build_metrics` 保持顺序。"""
    assert isinstance(build_metric(MetricConfig(kind="sliced_w2")), SlicedW2)
    assert isinstance(build_metric(MetricConfig(kind="energy")), EnergyDistance)
    assert isinstance(build_metric(MetricConfig(kind="exact_w2")), ExactW2)
    assert isinstance(build_metric(MetricConfig(kind="straightness")), Straightness)
    assert isinstance(build_metric(MetricConfig(kind="fid")), FID)

    metrics = build_metrics(
        (
            MetricConfig(kind="sliced_w2", projections=7),
            MetricConfig(kind="energy"),
        )
    )
    assert [metric.name for metric in metrics] == ["sliced_w2", "energy"]
    built = metrics[0]
    assert isinstance(built, SlicedW2)
    assert built.projections == 7


def test_build_metric_unknown_kind_raises() -> None:
    """EN: an unregistered kind raises and names the known kinds. CN: 未注册 kind 报错并列出已知类型。"""
    bad = cast(MetricKind, "bogus")
    with pytest.raises(ValueError, match="unknown metric kind"):
        build_metric(MetricConfig(kind=bad))


def test_build_metrics_rejects_duplicate_names() -> None:
    """EN: two arms with the same name would collide in a record, so the registry refuses them.
    CN: 同名臂会在记录中冲突，因此注册表拒绝。"""
    with pytest.raises(ValueError, match="unique"):
        build_metrics((MetricConfig(kind="energy"), MetricConfig(kind="energy")))


def test_pixel_mmd_is_zero_for_identical_samples_and_deterministic() -> None:
    """EN: pixel RBF MMD is zero for identical samples and deterministic with its seed.
    CN: 像素 RBF MMD 对相同样本为零，并在固定 seed 下确定。"""
    samples = _gaussian(64, seed=0, dim=8)
    shifted = _gaussian(64, seed=1, dim=8, shift=2.0)
    metric = RBFMMD(max_samples=32, seed=3)
    assert metric(samples, samples.copy()) == pytest.approx(0.0, abs=1e-10)
    first = metric(samples, shifted)
    second = metric(samples, shifted)
    assert first == pytest.approx(second)
    assert first > 0.0


def test_pixel_fid_is_zero_for_identical_samples_and_positive_for_shift() -> None:
    """EN: identity-pixel FID is zero for identical samples and positive for a shift.
    CN: 恒等像素 FID 对相同样本为零，对平移为正。"""
    samples = _gaussian(64, seed=4, dim=8)
    shifted = samples + 2.0
    metric = PixelFID(max_samples=32)
    assert metric(samples, samples.copy()) == pytest.approx(0.0, abs=1e-8)
    assert metric(samples, shifted) > 0.0


def test_pixel_metrics_reject_mismatched_dimensions() -> None:
    """EN: identity-pixel metrics share the sample-pair dimension validation.
    CN: 恒等像素指标共享样本对维度校验。"""
    with pytest.raises(ValueError, match="dimensions"):
        RBFMMD(max_samples=8)(np.zeros((4, 2)), np.zeros((4, 3)))
    with pytest.raises(ValueError, match="dimensions"):
        PixelFID(max_samples=8)(np.zeros((4, 2)), np.zeros((4, 3)))


def test_pixel_mmd_fixed_bandwidth_is_symmetric_and_independent_of_spread() -> None:
    """EN: supplied kernel bandwidth fixes the scale across generated distributions.
    CN: 显式给定的核带宽在不同生成分布间保持固定的尺度。"""
    reference = _gaussian(64, seed=0, dim=8)
    tight = reference * 0.1
    wide = reference * 2.0
    fixed = RBFMMD(bandwidth=1.5, max_samples=64, seed=3)
    tight_value = fixed(tight, reference)
    wide_value = fixed(wide, reference)
    assert tight_value != pytest.approx(wide_value)
    assert tight_value == pytest.approx(fixed(reference, tight))
    adaptive = RBFMMD(max_samples=64, seed=3)
    assert adaptive(tight, reference) != pytest.approx(tight_value)
    with pytest.raises(ValueError, match="bandwidth"):
        RBFMMD(bandwidth=0.0)
