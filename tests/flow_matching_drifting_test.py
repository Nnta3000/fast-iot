"""Tests for the one-step drifting trainer and field.

EN: These tests cover the package seam, not a toy study: the anti-symmetric field, a finite
one-step training step, the one-step sampler and the factory.
CN: 这些测试覆盖包接缝，不是 toy 研究：反对称场、有限的一步训练、一步采样与工厂。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flow_matching.config import (
    DatasetSpec,
    DriftTrainerConfig,
    GaussianDriftConfig,
    LaplacianDriftConfig,
    ModelConfig,
)
from flow_matching.data import build_dataset
from flow_matching.models import build_generator
from flow_matching.trainers import DriftTrainer, build_trainer
from flow_matching.trainers.drift import (
    GaussianDriftField,
    LaplacianDriftField,
    SumDriftField,
    build_drift_field,
    compute_drift,
    compute_drift_multi,
    compute_laplacian_separate,
    compute_score_drift,
)


def _generator(dim: int = 2) -> torch.nn.Module:
    """EN: a small MLP generator. CN: 小型 MLP 生成器。"""
    return build_generator(ModelConfig(kind="mlp", hidden=16, depth=2), dim=dim)


class _ZeroField:
    """A fake field for testing trainer injection."""

    def __call__(
        self,
        x: torch.Tensor,
        y_pos: torch.Tensor,
        y_neg: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return torch.zeros_like(x)


def test_drift_is_anti_symmetric_and_zero_on_matching_sets() -> None:
    """EN: V(p,q) = -V(q,p), and V=0 when the positive and negative sets are identical.
    CN: V(p,q) = -V(q,p)，正负集合相同时 V=0。"""
    x = torch.randn(5, 3)
    positive = torch.randn(7, 3)
    negative = torch.randn(4, 3)
    forward = compute_drift(x, positive, negative, temperature=0.2)
    reverse = compute_drift(x, negative, positive, temperature=0.2)
    assert torch.allclose(forward, -reverse, atol=1e-6)
    zero = compute_drift(x, positive, positive, temperature=0.2)
    assert torch.allclose(zero, torch.zeros_like(zero), atol=1e-6)


def test_separate_laplacian_field_is_anti_symmetric_and_zero_on_matching_sets() -> None:
    """EN: the separate-normalizer Laplacian field is anti-symmetric and zero on p = q.
    CN: 分离归一化的 Laplacian 场反对称，且 p = q 时为零。"""
    x = torch.randn(6, 3)
    positive = torch.randn(7, 3)
    negative = torch.randn(5, 3)
    forward = compute_laplacian_separate(
        x, positive, negative, temperature=0.2
    )
    reverse = compute_laplacian_separate(
        x, negative, positive, temperature=0.2
    )
    assert torch.allclose(forward, -reverse, atol=1e-6)
    zero = compute_laplacian_separate(x, positive, positive, temperature=0.2)
    assert torch.allclose(zero, torch.zeros_like(zero), atol=1e-6)


def test_drift_multi_sums_temperatures() -> None:
    """EN: the multi-temperature field is the sum of the individual fields.
    CN: 多温度场是各单独场之和。"""
    x = torch.randn(4, 2)
    positive = torch.randn(6, 2)
    negative = torch.randn(3, 2)
    values = compute_drift_multi(x, positive, negative, temperatures=(0.05, 0.2))
    expected = compute_drift(x, positive, negative, temperature=0.05) + compute_drift(
        x, positive, negative, temperature=0.2
    )
    assert torch.allclose(values, expected, atol=1e-6)


def test_score_field_is_zero_when_sets_match() -> None:
    """EN: the separate-softmax score field is zero when positives and negatives coincide.
    CN: 正负集合相同时，分离 softmax 的分数场为零。"""
    z = torch.randn(16, 3)
    y = torch.randn(16, 3)
    field = compute_score_drift(z, y, y, temperature=0.2)
    assert torch.allclose(field, torch.zeros_like(field), atol=1e-6)


def test_score_field_matches_gaussian_score_difference() -> None:
    """EN: for Gaussian p and q the field is the constant sigma^2 score difference, at x and z.
    CN: 对高斯 p、q，场为常数 sigma^2 分数差；在 x 与 z 处都成立。"""
    torch.manual_seed(0)
    count = 2048
    temperature = 0.5
    x = torch.randn(count, 2)
    y_pos = 1.0 + torch.randn(count, 2)
    y_neg = torch.randn(count, 2)
    # p = N((1, 1), I), q = N(0, I), Gaussian smoothing gives covariance (1 + sigma^2) I.
    expected_value = temperature**2 / (1.0 + temperature**2)
    expected = torch.tensor([expected_value, expected_value], dtype=x.dtype)
    field_x = compute_score_drift(x, y_pos, y_neg, temperature=temperature)
    field_z = compute_score_drift(
        x + temperature * torch.randn_like(x),
        y_pos,
        y_neg,
        temperature=temperature,
    )
    torch.testing.assert_close(field_x.mean(dim=0), expected, atol=0.05, rtol=0.0)
    torch.testing.assert_close(field_z.mean(dim=0), expected, atol=0.05, rtol=0.0)


def test_score_field_removes_the_matching_negative() -> None:
    """EN: `ignore_self` drops the diagonal for the same generated batch.
    CN: `ignore_self` 在同一生成批次中去除对角线。"""
    torch.manual_seed(1)
    z = torch.randn(8, 2)
    y_pos = torch.randn(8, 2)
    with_self = compute_score_drift(z, y_pos, z, temperature=0.2, ignore_self=True)
    without_self = compute_score_drift(z, y_pos, z, temperature=0.2, ignore_self=False)
    assert not torch.allclose(with_self, without_self)
    assert torch.isfinite(with_self).all()


@pytest.mark.parametrize("noised", [False, True])
def test_drift_trainer_gaussian_field_one_step(noised: bool) -> None:
    """EN: both Gaussian-field variants train one finite step and sample.
    CN: 两个高斯场变体都能完成一步有限训练并采样。"""
    dataset = build_dataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32)
    )
    config = DriftTrainerConfig(
        batch_size=8,
        n_pos=8,
        log_every=1,
        lr=1e-2,
        field_config=GaussianDriftConfig(sigma=0.2, noised=noised),
    )
    trainer = DriftTrainer(_generator(), config, device="cpu")
    result = trainer.fit(dataset, None, steps=1, seed=0, batch_size=8, device="cpu")
    assert np.isfinite(result.final_loss)
    samples = trainer.sample(5, seed=0)
    assert samples.shape == (5, 2)
    assert np.all(np.isfinite(samples))


def test_field_configs_validate_their_parameters() -> None:
    """EN: each field config owns its parameters and rejects invalid values.
    CN: 每个场配置拥有自己的参数并拒绝非法值。"""
    with pytest.raises(ValueError, match="sigma must be > 0"):
        GaussianDriftConfig(sigma=0.0)
    with pytest.raises(TypeError, match="noised"):
        GaussianDriftConfig(noised="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="normalization"):
        LaplacianDriftConfig(normalization="bad")  # type: ignore[arg-type]
    assert isinstance(
        DriftTrainerConfig(field_config=GaussianDriftConfig(sigma=0.2)).field_config,
        GaussianDriftConfig,
    )


def test_build_drift_field_maps_configs_to_classes() -> None:
    """EN: the factory maps each config to its field class; multiple temperatures become a sum.
    CN: 工厂把每个配置映射到场类；多温度变成求和场。"""
    single = build_drift_field(LaplacianDriftConfig(temperatures=(0.1,)))
    assert isinstance(single, LaplacianDriftField)
    multi = build_drift_field(LaplacianDriftConfig(temperatures=(0.1, 0.2)))
    assert isinstance(multi, SumDriftField)
    clean = build_drift_field(GaussianDriftConfig(sigma=0.1, noised=False))
    assert isinstance(clean, GaussianDriftField)
    assert clean.noised is False
    noised = build_drift_field(GaussianDriftConfig(sigma=0.1, noised=True))
    assert isinstance(noised, GaussianDriftField)
    assert noised.noised is True


def test_laplacian_field_joint_matches_the_function() -> None:
    """EN: the joint class is the existing function; separate normalization is finite.
    CN: joint 类就是既有函数；separate 归一化结果有限。"""
    x = torch.randn(8, 2)
    positive = torch.randn(7, 2)
    negative = torch.randn(8, 2)
    field = LaplacianDriftField(temperature=0.2, normalization="joint")
    expected = compute_drift(
        x, positive, negative, temperature=0.2, ignore_self=True
    )
    torch.testing.assert_close(field(x, positive, negative), expected)
    separate = LaplacianDriftField(temperature=0.2, normalization="separate")
    separate_expected = compute_laplacian_separate(
        x, positive, negative, temperature=0.2, ignore_self=True
    )
    torch.testing.assert_close(separate(x, positive, negative), separate_expected)


def test_gaussian_noised_field_needs_a_generator() -> None:
    """EN: the noised Gaussian field cannot draw z without a generator.
    CN: 加噪高斯场没有 generator 时无法抽取 z。"""
    x = torch.randn(4, 2)
    positive = torch.randn(4, 2)
    with pytest.raises(ValueError, match="Generator"):
        GaussianDriftField(sigma=0.2, noised=True)(x, positive, x)


def test_drift_trainer_one_step() -> None:
    """EN: one fit step is finite; sampling is one forward pass and has the right shape.
    CN: 一步训练损失有限；采样为一次前向且形状正确。"""
    dataset = build_dataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32)
    )
    config = DriftTrainerConfig(
        batch_size=8, n_pos=8, field_config=LaplacianDriftConfig(temperatures=(0.2,)), log_every=1, lr=1e-2
    )
    trainer = DriftTrainer(_generator(), config, device="cpu")
    result = trainer.fit(dataset, None, steps=1, seed=0, batch_size=8, device="cpu")
    assert result.steps == 1
    assert np.isfinite(result.final_loss)
    samples = trainer.sample(5, seed=0)
    assert samples.shape == (5, 2)
    assert np.all(np.isfinite(samples))


def test_drift_trainer_accepts_an_injected_field() -> None:
    """EN: the trainer calls an injected DriftField instead of building one from config.
    CN: 训练器调用注入的 DriftField，而不是从配置构建。"""
    dataset = build_dataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32)
    )
    config = DriftTrainerConfig(
        batch_size=8,
        n_pos=8,
        field_config=LaplacianDriftConfig(temperatures=(0.2,)),
        log_every=1,
        lr=1e-2,
    )
    trainer = DriftTrainer(
        _generator(), config, field=_ZeroField(), device="cpu"
    )
    result = trainer.fit(dataset, None, steps=1, seed=0, batch_size=8, device="cpu")
    assert result.final_loss == 0.0


def test_drift_sample_uses_the_evaluation_ema() -> None:
    """EN: sampling reads the EMA, not the raw model that generated the negatives.
    CN: 采样读取 EMA，而不是生成负样本的原始模型。"""
    dataset = build_dataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32)
    )
    config = DriftTrainerConfig(batch_size=8, n_pos=8, field_config=LaplacianDriftConfig(temperatures=(0.2,)), log_every=1)
    trainer = DriftTrainer(_generator(), config, device="cpu")
    trainer.fit(dataset, None, steps=1, seed=0, batch_size=8, device="cpu")
    before = trainer.sample(5, seed=3)
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.add_(1.0)
    after = trainer.sample(5, seed=3)
    assert np.allclose(before, after)


def test_drift_trainer_rejects_flow_matching_sampler() -> None:
    """EN: drifting is one-step; an NFE grid or Euler sampler is a usage error.
    CN: drifting 是一步式；NFE 网格或 Euler 采样器属于用法错误。"""
    trainer = DriftTrainer(_generator(), DriftTrainerConfig(batch_size=2), device="cpu")
    with pytest.raises(ValueError, match="steps=1"):
        trainer.sample(2, steps=2)
    with pytest.raises(ValueError, match="one_step"):
        trainer.sample(2, sampler="euler")


def test_drift_factory_and_generator_shape() -> None:
    """EN: the factory returns a DriftTrainer; the generator preserves `(b, d)`.
    CN: 工厂返回 DriftTrainer；生成器保持 `(b, d)`。"""
    generator = _generator(3)
    assert generator(torch.randn(4, 3)).shape == (4, 3)
    trainer = build_trainer(
        DriftTrainerConfig(batch_size=4), generator, device="cpu"
    )
    assert isinstance(trainer, DriftTrainer)
    with pytest.raises(ValueError, match="cost_model"):
        build_trainer(
            DriftTrainerConfig(batch_size=4),
            generator,
            device="cpu",
            cost_model=torch.nn.Linear(3, 3),
        )


def test_hydra_field_config_is_converted() -> None:
    """EN: the config loader turns a nested field mapping into the frozen subclass.
    CN: 配置加载器把嵌套场映射转换成冻结子类。"""
    from flow_matching.hydra_config import _trainer_from_raw

    trainer = _trainer_from_raw(
        {
            "kind": "drift",
            "field_config": {"kind": "gaussian", "sigma": 0.2, "noised": True},
        }
    )
    assert isinstance(trainer, DriftTrainerConfig)
    assert isinstance(trainer.field_config, GaussianDriftConfig)
    assert trainer.field_config.noised is True


def test_drift_arm_dry_run() -> None:
    """EN: an experiment arm with no coupling composes a generator and a drift trainer.
    CN: 没有 coupling 的实验臂可以组合生成器与 drift 训练器。"""
    from pathlib import Path

    from flow_matching.config import Arm, ExperimentSpec, MetricConfig
    from flow_matching.experiment import run_experiment

    arm = Arm(
        name="drift",
        dataset=DatasetSpec(kind="two_moons", dim=2),
        model=ModelConfig(kind="mlp", hidden=16),
        coupling=None,
        trainer=DriftTrainerConfig(batch_size=4),
        metrics=(MetricConfig(kind="sliced_w2", projections=4),),
    )
    spec = ExperimentSpec(
        name="dry", arms=(arm,), seeds=(0,), steps=1,
        out_root=Path("/tmp/flow_matching_drift_dry"),
    )
    paths = run_experiment(spec, dry_run=True)
    assert paths == [Path(".")]
