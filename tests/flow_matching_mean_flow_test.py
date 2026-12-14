"""Tests for the MeanFlow model, trainer and one-step sampler.

EN: These cover the two-time model contract, the (t,r) sampler, the JVP training step, the
one-step sampler, checkpointing and the experiment factory. They are a package seam, not a
toy study.
CN: 覆盖两时间模型契约、(t,r) 采样、JVP 训练步、一步采样、检查点与实验工厂。这里测试包接缝，
不是 toy 研究。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from flow_matching.config import (
    DatasetSpec,
    MeanFlowTrainerConfig,
    MetricConfig,
    ModelConfig,
)
from flow_matching.contracts import Dataset, MeanFlowPrediction
from flow_matching.data import build_dataset
from flow_matching.experiment import run_experiment
from flow_matching.config import Arm, ExperimentSpec
from flow_matching.models import MeanFlowMLP, build_mean_flow_model
from flow_matching.trainers import MeanFlowTrainer, build_trainer
from flow_matching.trainers.mean_flow import sample_mean_flow_times


def _model(
    *,
    prediction: MeanFlowPrediction = "x",
    dim: int = 2,
    hidden: int = 16,
) -> MeanFlowMLP:
    """EN: small two-time MLP. CN: 小型两时间 MLP。"""
    return MeanFlowMLP(
        dim,
        ModelConfig(kind="mlp", hidden=hidden, depth=2, time_features=2),
        prediction=prediction,
    )


def _config(*, prediction: MeanFlowPrediction = "x") -> MeanFlowTrainerConfig:
    """EN: small CPU training config. CN: 小型 CPU 训练配置。"""
    return MeanFlowTrainerConfig(
        batch_size=8,
        lr=1e-2,
        log_every=1,
        prediction=prediction,
    )


def _dataset() -> Dataset:
    """EN: small two-moons training set. CN: 小型 two-moons 训练集。"""
    return build_dataset(DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32))


@pytest.mark.parametrize("prediction", ["x", "u"])
def test_mean_flow_model_shapes(prediction: MeanFlowPrediction) -> None:
    """EN: the two-time model returns the same shape for x and u predictions.
    CN: 两时间模型在 x/u 预测下返回同形输出。"""
    model = _model(prediction=prediction)
    z = torch.randn(5, 2)
    t = torch.rand(5) * 0.9 + 0.05
    r = t * torch.rand(5)
    output = model(z, r, t)
    assert output.shape == z.shape
    assert model.prediction == prediction


class _LinearXModel(torch.nn.Module):
    """x(z,r,t) = z - t * velocity, whose average velocity is constant."""

    prediction = "x"

    def __init__(self, velocity: torch.Tensor) -> None:
        super().__init__()
        self.velocity = velocity
        self.dummy = torch.nn.Parameter(torch.zeros(()))
        self.dim = int(velocity.shape[0])

    def forward(
        self,
        z: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        return z - t[:, None] * self.velocity


def test_mean_flow_jvp_is_zero_for_constant_velocity() -> None:
    """EN: for a linear x-model the compound field equals the constant velocity, so the loss is 0.
    CN: 对线性 x 模型，复合场等于常速度，损失为零。"""
    velocity = torch.tensor([1.0, -2.0])
    trainer = MeanFlowTrainer(
        _LinearXModel(velocity), _config(), device="cpu"
    )
    z = torch.randn(6, 2)
    t = torch.rand(6) * 0.8 + 0.1
    r = t * torch.rand(6)
    v = velocity.expand_as(z)
    loss = trainer._mean_flow_loss(z, r, t, v)  # noqa: SLF001 - the JVP seam is the test
    assert torch.allclose(loss, torch.zeros(()), atol=1e-6)


class _GaussianXModel(torch.nn.Module):
    """x-model whose induced average velocity is the analytic Gaussian-path solution."""

    prediction = "x"

    def __init__(self, sigma_data: float, dim: int = 3) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)
        self.dim = int(dim)
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(
        self,
        z: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        data = self.sigma_data
        sigma_t = torch.sqrt((1.0 - t).square() * data**2 + t.square())
        sigma_r = torch.sqrt((1.0 - r).square() * data**2 + r.square())
        v = z * ((t - (1.0 - t) * data**2) / sigma_t.square())[:, None]
        gap = t - r
        safe_gap = gap.clamp_min(1.0e-12)
        u = z * ((1.0 - sigma_r / sigma_t) / safe_gap)[:, None]
        u = torch.where(gap[:, None] <= 1.0e-12, v, u)
        return z - t[:, None] * u


def test_mean_flow_pipeline_matches_gaussian_oracle() -> None:
    """EN: the full x -> u -> JVP -> V pipeline matches the analytic Gaussian velocity.
    CN: 完整的 x -> u -> JVP -> V 管线与高斯路径的解析速度一致。"""
    torch.manual_seed(0)
    dtype = torch.float64
    z = torch.randn(9, 3, dtype=dtype)
    r = torch.rand(9, dtype=dtype) * 0.5
    t = r + 0.15 + torch.rand(9, dtype=dtype) * 0.25
    data_sigma = 0.7
    sigma_t = torch.sqrt((1.0 - t).square() * data_sigma**2 + t.square())
    v = z * ((t - (1.0 - t) * data_sigma**2) / sigma_t.square())[:, None]
    trainer = MeanFlowTrainer(
        _GaussianXModel(data_sigma), _config(), device="cpu"
    )
    loss = trainer._mean_flow_loss(z, r, t, v)  # noqa: SLF001 - the pipeline is the test
    assert float(loss) < 1.0e-10


def test_mean_flow_model_rejects_bad_interval() -> None:
    """EN: the model enforces the MeanFlow domain 0 <= r <= t.
    CN: 模型强制 MeanFlow 定义域 0 <= r <= t。"""
    model = _model()
    z = torch.randn(3, 2)
    with pytest.raises(ValueError, match="r <= t"):
        model(z, torch.tensor([0.9, 0.9, 0.9]), torch.tensor([0.1, 0.1, 0.1]))


def test_time_sampler_domain_and_equal_fraction() -> None:
    """EN: t is in [min_time, 1], r <= t, and r=t has the configured probability.
    CN: t 在 [min_time, 1]，r <= t，r=t 的频率接近配置概率。"""
    config = MeanFlowTrainerConfig(t_std=0.8, r_equal_prob=0.5, min_time=1e-3)
    generator = torch.Generator().manual_seed(0)
    t, r = sample_mean_flow_times(
        4000,
        config=config,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert bool((t >= 1e-3).all()) and bool((t <= 1.0).all())
    assert bool((r >= 0.0).all()) and bool((r <= t).all())
    equal_fraction = float((r == t).to(torch.float32).mean())
    assert abs(equal_fraction - 0.5) < 0.03


def test_mean_flow_config_validation() -> None:
    """EN: invalid prediction and sampler parameters fail early.
    CN: 非法预测空间与采样参数尽早失败。"""
    with pytest.raises(ValueError, match="prediction"):
        MeanFlowTrainerConfig(prediction="v")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="t_std"):
        MeanFlowTrainerConfig(t_std=0.0)
    with pytest.raises(ValueError, match="r_equal_prob"):
        MeanFlowTrainerConfig(r_equal_prob=1.5)
    with pytest.raises(ValueError, match="min_time"):
        MeanFlowTrainerConfig(min_time=0.0)
    with pytest.raises(ValueError, match="uniform_prob"):
        MeanFlowTrainerConfig(uniform_prob=1.5)
    with pytest.raises(ValueError, match="corner_prob"):
        MeanFlowTrainerConfig(corner_prob=-0.1)
    with pytest.raises(ValueError, match="grad_clip"):
        MeanFlowTrainerConfig(grad_clip=-1.0)


def test_time_sampler_boundary_options() -> None:
    """EN: uniform and corner mixtures produce valid pairs and the exact inference corner.
    CN: 均匀与角点混合产生合法配对，并覆盖精确推理角点。"""
    generator = torch.Generator().manual_seed(2)
    corner = MeanFlowTrainerConfig(corner_prob=1.0)
    t, r = sample_mean_flow_times(
        64,
        config=corner,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert torch.allclose(t, torch.ones_like(t))
    assert torch.allclose(r, torch.zeros_like(r))

    uniform = MeanFlowTrainerConfig(uniform_prob=1.0)
    t, r = sample_mean_flow_times(
        256,
        config=uniform,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert bool((t >= uniform.min_time).all()) and bool((t <= 1.0).all())
    assert bool((r >= 0.0).all()) and bool((r <= t).all())


@pytest.mark.parametrize("prediction", ["x", "u"])
def test_mean_flow_trainer_one_step_and_sample(prediction: MeanFlowPrediction) -> None:
    """EN: both prediction spaces train one finite JVP step and sample in one forward pass.
    CN: 两个预测空间都能完成一次有限 JVP 训练并一步采样。"""
    trainer = MeanFlowTrainer(
        _model(prediction=prediction), _config(prediction=prediction), device="cpu"
    )
    result = trainer.fit(
        _dataset(),
        None,
        steps=1,
        seed=0,
        batch_size=8,
        device="cpu",
    )
    assert np.isfinite(result.final_loss)
    samples = trainer.sample(5, seed=0)
    assert samples.shape == (5, 2)
    assert np.all(np.isfinite(samples))


def test_mean_flow_trainer_rejects_coupling_and_nfe() -> None:
    """EN: MeanFlow uses independent pairs and one forward pass at sampling.
    CN: MeanFlow 使用独立配对，采样为一次前向。"""
    trainer = MeanFlowTrainer(_model(), _config(), device="cpu")
    with pytest.raises(ValueError, match="coupling=None"):
        trainer.fit(
            _dataset(),
            object(),  # type: ignore[arg-type]
            steps=1,
            seed=0,
            batch_size=8,
            device="cpu",
        )
    with pytest.raises(ValueError, match="steps=1"):
        trainer.sample(2, steps=2)
    with pytest.raises(ValueError, match="one_step"):
        trainer.sample(2, sampler="euler")


def test_mean_flow_checkpoint_round_trip() -> None:
    """EN: model, optimiser, EMA and step survive a save/load cycle.
    CN: 模型、优化器、EMA 与步数可经过 save/load。"""
    torch.manual_seed(0)
    trainer = MeanFlowTrainer(_model(), _config(), device="cpu")
    trainer.fit(
        _dataset(),
        None,
        steps=1,
        seed=0,
        batch_size=8,
        device="cpu",
    )
    before = trainer.sample(4, seed=3)
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir)
        trainer.save(path)
        torch.manual_seed(1)
        restored = MeanFlowTrainer(_model(), _config(), device="cpu")
        restored.load(path)
        after = restored.sample(4, seed=3)
    assert np.allclose(before, after)


def test_mean_flow_hydra_loader() -> None:
    """EN: the config loader accepts the mean_flow trainer kind.
    CN: 配置加载器接受 mean_flow 训练器类型。"""
    from flow_matching.hydra_config import _trainer_from_raw

    trainer = _trainer_from_raw(
        {"kind": "mean_flow", "prediction": "u", "batch_size": 4}
    )
    assert isinstance(trainer, MeanFlowTrainerConfig)
    assert trainer.prediction == "u"


def test_mean_flow_factory_and_experiment(tmp_path: Path) -> None:
    """EN: the factory, model builder and experiment evaluator dispatch on MeanFlow.
    CN: 工厂、模型构建器与实验评估器按 MeanFlow 分发。"""
    config = _config()
    trainer = build_trainer(config, _model(), device="cpu")
    assert isinstance(trainer, MeanFlowTrainer)
    assert isinstance(
        build_mean_flow_model(ModelConfig(kind="mlp", hidden=8), dim=2), MeanFlowMLP
    )
    with pytest.raises(ValueError, match="not implemented"):
        build_mean_flow_model(ModelConfig(kind="dit"), dim=2)

    arm = Arm(
        name="mean_flow",
        dataset=DatasetSpec(kind="two_moons", dim=2, n_train=32, n_eval=16),
        model=ModelConfig(kind="mlp", hidden=8),
        coupling=None,
        trainer=MeanFlowTrainerConfig(batch_size=4),
        metrics=(MetricConfig(kind="sliced_w2", projections=4),),
    )
    spec = ExperimentSpec(
        name="mean_flow",
        arms=(arm,),
        seeds=(0,),
        steps=1,
        out_root=tmp_path,
    )
    assert run_experiment(spec, tensorboard=False) != [Path(".")]
