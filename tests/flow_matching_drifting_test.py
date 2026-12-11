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
    ModelConfig,
)
from flow_matching.data import build_dataset
from flow_matching.models import build_generator
from flow_matching.trainers import DriftTrainer, build_trainer
from flow_matching.trainers.drift import compute_drift, compute_drift_multi, compute_score_drift


def _generator(dim: int = 2) -> torch.nn.Module:
    """EN: a small MLP generator. CN: 小型 MLP 生成器。"""
    return build_generator(ModelConfig(kind="mlp", hidden=16, depth=2), dim=dim)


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


@pytest.mark.parametrize("field_kind", ["score_x", "score_z"])
def test_drift_trainer_score_field_one_step(field_kind: str) -> None:
    """EN: both score-field variants train one finite step and sample.
    CN: 两个分数场变体都能完成一步有限训练并采样。"""
    dataset = build_dataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32)
    )
    config = DriftTrainerConfig(
        batch_size=8,
        n_pos=8,
        temperatures=(0.2,),
        log_every=1,
        lr=1e-2,
        field_kind=field_kind,
    )
    trainer = DriftTrainer(_generator(), config, device="cpu")
    result = trainer.fit(dataset, None, steps=1, seed=0, batch_size=8, device="cpu")
    assert np.isfinite(result.final_loss)
    samples = trainer.sample(5, seed=0)
    assert samples.shape == (5, 2)
    assert np.all(np.isfinite(samples))


def test_drift_config_validates_score_fields() -> None:
    """EN: score fields use one bandwidth and a known field kind.
    CN: 分数场只接受一个带宽，且 field_kind 必须已知。"""
    with pytest.raises(ValueError, match="one Gaussian bandwidth"):
        DriftTrainerConfig(field_kind="score_x", temperatures=(0.1, 0.2))
    with pytest.raises(ValueError, match="field_kind"):
        DriftTrainerConfig(field_kind="unknown")


def test_drift_trainer_one_step() -> None:
    """EN: one fit step is finite; sampling is one forward pass and has the right shape.
    CN: 一步训练损失有限；采样为一次前向且形状正确。"""
    dataset = build_dataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32)
    )
    config = DriftTrainerConfig(
        batch_size=8, n_pos=8, temperatures=(0.2,), log_every=1, lr=1e-2
    )
    trainer = DriftTrainer(_generator(), config, device="cpu")
    result = trainer.fit(dataset, None, steps=1, seed=0, batch_size=8, device="cpu")
    assert result.steps == 1
    assert np.isfinite(result.final_loss)
    samples = trainer.sample(5, seed=0)
    assert samples.shape == (5, 2)
    assert np.all(np.isfinite(samples))


def test_drift_sample_uses_the_evaluation_ema() -> None:
    """EN: sampling reads the EMA, not the raw model that generated the negatives.
    CN: 采样读取 EMA，而不是生成负样本的原始模型。"""
    dataset = build_dataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32)
    )
    config = DriftTrainerConfig(batch_size=8, n_pos=8, temperatures=(0.2,), log_every=1)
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
