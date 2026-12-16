"""Tests for the MeanFlow model, trainer and one-step sampler.

EN: These cover the two-time model contract, the (t,r) sampler, the JVP training step, the
one-step sampler, checkpointing and the experiment factory. They are a package seam, not a
toy study.
CN: 覆盖两时间模型契约、(t,r) 采样、JVP 训练步、一步采样、检查点与实验工厂。这里测试包接缝，
不是 toy 研究。
"""

from __future__ import annotations

import copy
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Float

from flow_matching.config import (
    DatasetSpec,
    DriftTrainerConfig,
    LaplacianDriftConfig,
    MeanFlowDriftConfig,
    MeanFlowTrainerConfig,
    MetricConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import Dataset, MeanFlowPrediction, Split
from flow_matching.data import build_dataset
from flow_matching.experiment import run_experiment
from flow_matching.config import Arm, ExperimentSpec
from flow_matching.models import MeanFlowMLP, build_mean_flow_model
from flow_matching.models.mean_flow import flow_map
from flow_matching.time_sampling import sample_time_pairs
from flow_matching.trainers import DriftTrainer, MeanFlowTrainer, build_trainer
from flow_matching.trainers.drift import (
    DriftField,
    LaplacianDriftField,
    build_drift_field,
    compute_drift,
)
from flow_matching.trainers.mean_flow import (
    DriftTimes,
    median_pairwise_scale,
    sample_drift_times,
    sample_mean_flow_times,
    two_time_drift_loss,
)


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

    prediction: MeanFlowPrediction = "x"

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

    prediction: MeanFlowPrediction = "x"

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


def test_flow_map_identities() -> None:
    """EN: the flow map is the identity on r=t and the one-step generator at (0,1).
    CN: 流映射在 r=t 时是恒等映射，在 (0,1) 时是一步生成器。"""
    torch.manual_seed(0)
    z = torch.randn(7, 3)
    t = 0.2 + 0.7 * torch.rand(7)
    for prediction in ("x", "u"):
        model = _model(prediction=prediction, dim=3, hidden=8)
        identity = flow_map(model, z, t, t)
        assert torch.allclose(identity, z, atol=1e-6)
        one_step = flow_map(
            model,
            z,
            torch.zeros_like(t),
            torch.ones_like(t),
        )
        output = model(z, torch.zeros_like(t), torch.ones_like(t))
        expected = output if prediction == "x" else z - output
        assert torch.allclose(one_step, expected, atol=1e-6)


def test_flow_map_matches_gaussian_oracle() -> None:
    """EN: the flow map reproduces the analytic Gaussian map (sigma_r / sigma_t) z.
    CN: 流映射复现高斯路径的解析映射 (sigma_r / sigma_t) z。"""
    dtype = torch.float64
    torch.manual_seed(1)
    z = torch.randn(9, 3, dtype=dtype)
    r = 0.4 * torch.rand(9, dtype=dtype)
    t = r + 0.2 + 0.4 * torch.rand(9, dtype=dtype)
    data_sigma = 0.7
    sigma_t = torch.sqrt((1.0 - t).square() * data_sigma**2 + t.square())
    sigma_r = torch.sqrt((1.0 - r).square() * data_sigma**2 + r.square())
    model = _GaussianXModel(data_sigma, dim=3).to(dtype=dtype)
    value = flow_map(model, z, r, t)
    expected = (sigma_r / sigma_t)[:, None] * z
    assert torch.allclose(value, expected, atol=1e-10)


def test_drift_time_sampler_modes() -> None:
    """EN: corner, IntermediateDrift and IntermediateMultiDrift modes produce valid pairs.
    CN: corner、IntermediateDrift 与 IntermediateMultiDrift 模式产生合法的组配对。"""
    generator = torch.Generator().manual_seed(3)
    corner = MeanFlowDriftConfig(pair_mode="corner")
    times = sample_drift_times(
        4,
        config=corner,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert torch.allclose(times.t, torch.ones_like(times.t))
    assert torch.allclose(times.r, torch.zeros_like(times.r))

    intermediate = MeanFlowDriftConfig(
        pair_mode="IntermediateDrift",
        sampler=TimeSamplerConfig(
            kind="logit_normal", off_diagonal_prob=1.0, corner_prob=0.0, min_time=0.1
        ),
    )
    times = sample_drift_times(
        256,
        config=intermediate,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert torch.allclose(times.r, torch.zeros_like(times.r))
    assert bool((times.t >= intermediate.sampler.min_time).all()) and bool(
        (times.t <= 1.0).all()
    )

    multi = MeanFlowDriftConfig(
        pair_mode="IntermediateMultiDrift",
        r_zero_prob=0.0,
        sampler=TimeSamplerConfig(
            kind="logit_normal", off_diagonal_prob=1.0, corner_prob=0.0, min_time=0.1
        ),
    )
    times = sample_drift_times(
        256,
        config=multi,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert bool((times.r >= 0.0).all()) and bool((times.r <= times.t).all())


def test_median_pairwise_scale_and_degenerate_group() -> None:
    """EN: the per-group scale is the median distance and stays positive for duplicates.
    CN: 每组尺度是中位距离，重复点也保持正值。"""
    positives = torch.tensor(
        [
            [[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]],
            [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        ]
    )
    scale = median_pairwise_scale(positives)
    assert torch.allclose(scale[0], torch.tensor(4.0), atol=1e-6)
    assert float(scale[1]) > 0.0


def test_mean_flow_drift_config_explicit_weighting_and_feature_scale_validation() -> None:
    """EN: the explicit weighting and optional feature scale validate their domains.
    CN: 显式权重与可选特征尺度校验取值范围。"""
    with pytest.raises(ValueError, match="loss_weighting"):
        MeanFlowDriftConfig(loss_weighting="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="feature_scale"):
        MeanFlowDriftConfig(feature_scale=0.0)
    with pytest.raises(TypeError, match="feature_scale"):
        MeanFlowDriftConfig(feature_scale="x")  # type: ignore[arg-type]
    config = MeanFlowDriftConfig(feature_scale=2.5, loss_weighting="normalized")
    assert config.feature_scale == 2.5
    assert config.loss_weighting == "normalized"


def test_two_time_drift_loss_corner_is_plain_drifting() -> None:
    """EN: at (0,1), raw weighting matches raw drifting and normalized weighting is explicit.
    CN: 在 (0,1) 处，raw 权重匹配原始 drifting，normalized 权重是显式选项。"""
    torch.manual_seed(4)
    velocity = torch.tensor([0.5, -0.25])
    model = _LinearXModel(velocity)
    config = MeanFlowDriftConfig(
        pair_mode="corner",
        batch_size=4,
        group_size=2,
        positives=2,
        min_gap=0.05,
        field_config=LaplacianDriftConfig(temperatures=(0.1,)),
    )
    x = torch.tensor([[[0.0, 0.0], [1.0, 1.0]]])
    epsilon = torch.tensor([[[2.0, 0.0], [0.0, 2.0]]])
    positive_x = torch.tensor([[[0.25, 0.5], [-0.5, 1.0]]])
    positive_epsilon = torch.zeros_like(positive_x)
    times = DriftTimes(t=torch.ones(1), r=torch.zeros(1))
    loss, diagnostics = two_time_drift_loss(
        model,
        _field(),
        config,
        x=x,
        epsilon=epsilon,
        positive_x=positive_x,
        positive_epsilon=positive_epsilon,
        times=times,
    )
    y = epsilon - velocity
    scale = median_pairwise_scale(positive_x)
    y_norm = (y / scale[0])[0]
    pos_norm = (positive_x / scale[0])[0]
    drift = compute_drift(
        y_norm.detach(), pos_norm, y_norm.detach(), temperature=0.1
    )
    raw_current = y[0]
    drift_raw = drift * scale[0]
    expected_raw = (
        (raw_current - (raw_current.detach() + drift_raw).detach()) ** 2
    ).mean()
    assert torch.allclose(loss, expected_raw, atol=1e-6)
    assert torch.allclose(
        loss, ((y_norm - (y_norm.detach() + drift).detach()) ** 2).mean() * scale[0] ** 2,
        atol=1e-6,
    )
    normalized_config = replace(config, loss_weighting="normalized")
    loss_norm, _ = two_time_drift_loss(
        model,
        _field(),
        normalized_config,
        x=x,
        epsilon=epsilon,
        positive_x=positive_x,
        positive_epsilon=positive_epsilon,
        times=times,
    )
    expected_norm = ((y_norm - (y_norm.detach() + drift).detach()) ** 2).mean()
    assert torch.allclose(loss_norm, expected_norm, atol=1e-6)
    assert torch.allclose(loss, loss_norm * scale[0] ** 2, atol=1e-6)
    assert diagnostics.valid_fraction == 1.0


class _TinyCornerBody(torch.nn.Module):
    """EN: small trainable map shared by the Drift/MeanFlow parity test. CN: Drift/MeanFlow 等价性测试共享的小型可训练映射。"""

    def __init__(self, dim: int = 4, hidden: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class _GeneratorFromBody(torch.nn.Module):
    """EN: time-free adapter for DriftTrainer. CN: DriftTrainer 的无时间适配器。"""

    def __init__(self, body: _TinyCornerBody) -> None:
        super().__init__()
        self.body = body
        self.dim = body.dim

    def forward(self, epsilon: torch.Tensor) -> torch.Tensor:
        return self.body(epsilon)


class _MeanFlowFromBody(torch.nn.Module):
    """EN: corner MeanFlow adapter sharing the same body. CN: 共享主体的角点 MeanFlow 适配器。"""

    prediction: MeanFlowPrediction = "x"

    def __init__(self, body: _TinyCornerBody) -> None:
        super().__init__()
        self.body = body
        self.dim = body.dim

    def forward(
        self, z: torch.Tensor, r: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        del r, t
        return self.body(z)


class _FixedDataset:
    """EN: returns fixed positives for one-step parity testing. CN: 为一步等价性测试返回固定正样本。"""

    spec: DatasetSpec

    def __init__(self, rows: torch.Tensor) -> None:
        self._rows = rows.detach().cpu().numpy()
        self.spec = DatasetSpec(
            kind="two_moons",
            dim=int(rows.shape[1]),
            n_train=int(rows.shape[0]),
            n_eval=1,
        )

    def sample(
        self,
        n: int,
        *,
        split: Split,
        rng: np.random.Generator,
    ) -> Float[np.ndarray, "n d"]:
        del split, rng
        if n > self._rows.shape[0]:
            raise ValueError(f"requested {n} rows, only {self._rows.shape[0]} fixed")
        return np.asarray(self._rows[:n], dtype=np.float64)


def test_corner_two_time_loss_matches_drift_trainer_loss_and_gradients() -> None:
    """EN: with the same map, batch, positives and field, corner raw loss/gradients equal DriftTrainer.
    CN: 相同映射、批次、正样本与场下，corner raw 损失和梯度与 DriftTrainer 一致。"""
    dim = 4
    batch = 8
    positives = 8
    seed = 0
    raw_temperature = 0.3
    torch.manual_seed(123)
    initial_body = _TinyCornerBody(dim=dim, hidden=6).double()
    drift_body = copy.deepcopy(initial_body)
    mf_body = copy.deepcopy(initial_body)
    positive = torch.randn((positives, dim), dtype=torch.float64)
    dataset = _FixedDataset(positive)
    noise_generator = torch.Generator(device="cpu").manual_seed(seed)
    epsilon = torch.randn((batch, dim), generator=noise_generator, dtype=torch.float64)

    drift_config = DriftTrainerConfig(
        kind="drift",
        lr=1.0e-3,
        batch_size=batch,
        ema_decay=0.999,
        log_every=1,
        n_pos=positives,
        feature_kind="identity",
        field_config=LaplacianDriftConfig(temperatures=(raw_temperature,)),
    )
    drift_trainer = DriftTrainer(
        _GeneratorFromBody(drift_body), drift_config, device="cpu"
    )
    drift_result = drift_trainer.fit(
        dataset,
        None,
        steps=1,
        seed=seed,
        batch_size=batch,
        device="cpu",
    )

    scale = float(median_pairwise_scale(positive.unsqueeze(0))[0])
    relative_temperature = raw_temperature / scale
    mf_config = MeanFlowDriftConfig(
        weight=1.0,
        pair_mode="corner",
        batch_size=batch,
        group_size=batch,
        positives=positives,
        field_config=LaplacianDriftConfig(temperatures=(relative_temperature,)),
        min_gap=0.05,
        warmup_steps=0,
        loss_weighting="raw",
        feature_scale=scale,
    )
    mf_field = build_drift_field(mf_config.field_config)
    x = torch.zeros((1, batch, dim), dtype=torch.float64)
    positive_epsilon = torch.zeros((1, positives, dim), dtype=torch.float64)
    times = DriftTimes(
        t=torch.ones(1, dtype=torch.float64),
        r=torch.zeros(1, dtype=torch.float64),
    )
    mf_model = _MeanFlowFromBody(mf_body)
    mf_loss, _diagnostics = two_time_drift_loss(
        mf_model,
        mf_field,
        mf_config,
        x=x,
        epsilon=epsilon.unsqueeze(0),
        positive_x=positive.unsqueeze(0),
        positive_epsilon=positive_epsilon,
        times=times,
    )
    mf_loss.backward()
    assert float(mf_loss.detach()) == pytest.approx(float(drift_result.final_loss), rel=1e-5, abs=1e-7)
    for (drift_name, drift_param), (mf_name, mf_param) in zip(
        drift_body.named_parameters(), mf_body.named_parameters(), strict=True
    ):
        assert drift_name == mf_name
        assert drift_param.grad is not None
        assert mf_param.grad is not None
        torch.testing.assert_close(
            drift_param.grad, mf_param.grad, atol=1e-6, rtol=1e-5
        )


def _field() -> DriftField:
    """EN: the Laplacian field used by the corner equivalence test.
    CN: 角点等价性测试使用的 Laplacian 场。"""
    return LaplacianDriftField(temperature=0.1)


def test_mean_flow_model_rejects_bad_interval() -> None:
    """EN: the model enforces the MeanFlow domain 0 <= r <= t.
    CN: 模型强制 MeanFlow 定义域 0 <= r <= t。"""
    model = _model()
    z = torch.randn(3, 2)
    with pytest.raises(ValueError, match="r <= t"):
        model(z, torch.tensor([0.9, 0.9, 0.9]), torch.tensor([0.1, 0.1, 0.1]))


def test_time_sampler_domain_and_equal_fraction() -> None:
    """EN: t is in [min_time, 1], r <= t, and the off-diagonal probability is respected.
    CN: t 在 [min_time, 1]，r <= t，且非对角比例符合配置。"""
    sampler = TimeSamplerConfig(
        kind="logit_normal",
        logit_mean=0.8,
        logit_std=0.8,
        pairing="sorted_independent",
        off_diagonal_prob=0.5,
        min_time=1e-3,
    )
    config = MeanFlowTrainerConfig(sampler=sampler)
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
    off_diagonal_fraction = float((r < t).to(torch.float32).mean())
    assert abs(off_diagonal_fraction - 0.5) < 0.03


def test_paper_time_sampler_is_sorted_independent() -> None:
    """EN: the paper sampler sorts two independent draws and respects the off-diagonal mass.
    CN: 论文采样器对两个独立样本排序，并遵守非对角质量。"""
    sampler = TimeSamplerConfig(
        kind="logit_normal",
        logit_mean=-0.4,
        logit_std=1.0,
        pairing="sorted_independent",
        off_diagonal_prob=0.25,
        min_time=1e-3,
    )
    generator = torch.Generator().manual_seed(5)
    pairs = sample_time_pairs(
        8000,
        config=sampler,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert bool((pairs.t >= 1e-3).all()) and bool((pairs.t <= 1.0).all())
    assert bool((pairs.r >= 0.0).all()) and bool((pairs.r <= pairs.t).all())
    off_diagonal = float((pairs.r < pairs.t).to(torch.float32).mean())
    assert abs(off_diagonal - 0.25) < 0.02
    assert float(pairs.t.mean()) >= float(pairs.r.mean())


def test_mean_flow_config_validation() -> None:
    """EN: invalid prediction, sampler and drift parameters fail early.
    CN: 非法预测空间、采样器与漂移参数尽早失败。"""
    with pytest.raises(ValueError, match="prediction"):
        MeanFlowTrainerConfig(prediction="v")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TimeSamplerConfig"):
        MeanFlowTrainerConfig(sampler=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_time"):
        MeanFlowTrainerConfig(
            prediction="x", sampler=TimeSamplerConfig(min_time=0.0)
        )
    with pytest.raises(ValueError, match="logit_std"):
        TimeSamplerConfig(logit_std=0.0)
    with pytest.raises(ValueError, match="off_diagonal_prob"):
        TimeSamplerConfig(off_diagonal_prob=1.5)
    with pytest.raises(ValueError, match="min_time"):
        TimeSamplerConfig(min_time=1.0)
    with pytest.raises(ValueError, match="corner_prob"):
        TimeSamplerConfig(corner_prob=-0.1)
    with pytest.raises(ValueError, match="pairing"):
        TimeSamplerConfig(pairing="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grad_clip"):
        MeanFlowTrainerConfig(grad_clip=-1.0)
    with pytest.raises(ValueError, match="pmf_weight"):
        MeanFlowTrainerConfig(pmf_weight=-1.0)
    with pytest.raises(ValueError, match="pmf_weight=0 requires"):
        MeanFlowTrainerConfig(pmf_weight=0.0)
    with pytest.raises(TypeError, match="MeanFlowDriftConfig"):
        MeanFlowTrainerConfig(drift=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight"):
        MeanFlowDriftConfig(weight=-1.0)
    with pytest.raises(ValueError, match="pair_mode"):
        MeanFlowDriftConfig(pair_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="group_size"):
        MeanFlowDriftConfig(group_size=1)
    with pytest.raises(ValueError, match="divisible"):
        MeanFlowDriftConfig(batch_size=6, group_size=4)
    with pytest.raises(ValueError, match="positives"):
        MeanFlowDriftConfig(positives=1)
    with pytest.raises(ValueError, match="min_gap"):
        MeanFlowDriftConfig(min_gap=1.0)
    with pytest.raises(ValueError, match="feature_kind"):
        MeanFlowDriftConfig(feature_kind="encoder")
    with pytest.raises(ValueError, match="r_thr"):
        MeanFlowDriftConfig(r_thr=0.0)


def test_time_sampler_boundary_options() -> None:
    """EN: uniform and corner options produce valid pairs and the exact inference corner.
    CN: 均匀与角点选项产生合法配对，并覆盖精确推理角点。"""
    generator = torch.Generator().manual_seed(2)
    corner = MeanFlowTrainerConfig(
        sampler=TimeSamplerConfig(corner_prob=1.0)
    )
    t, r = sample_mean_flow_times(
        64,
        config=corner,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert torch.allclose(t, torch.ones_like(t))
    assert torch.allclose(r, torch.zeros_like(r))

    uniform = MeanFlowTrainerConfig(sampler=TimeSamplerConfig(kind="uniform"))
    t, r = sample_mean_flow_times(
        256,
        config=uniform,
        generator=generator,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert bool((t >= uniform.sampler.min_time).all()) and bool((t <= 1.0).all())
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


def test_mean_flow_trainer_with_two_time_drift_smoke() -> None:
    """EN: IntermediateMultiDrift trains two finite steps and keeps sampling finite.
    CN: IntermediateMultiDrift 能完成两步有限训练，并保持采样有限。"""
    drift = MeanFlowDriftConfig(
        weight=0.1,
        pair_mode="IntermediateMultiDrift",
        batch_size=8,
        group_size=4,
        positives=8,
        field_config=LaplacianDriftConfig(temperatures=(0.1,)),
        warmup_steps=0,
    )
    config = MeanFlowTrainerConfig(
        batch_size=8,
        lr=1e-2,
        log_every=1,
        prediction="x",
        grad_clip=1.0,
        drift=drift,
    )
    trainer = MeanFlowTrainer(_model(), config, device="cpu")
    result = trainer.fit(
        _dataset(),
        None,
        steps=2,
        seed=0,
        batch_size=8,
        device="cpu",
    )
    assert np.isfinite(result.final_loss)
    assert np.isfinite(result.metrics["drift_loss"])
    assert result.metrics["drift_norm"] >= 0.0
    samples = trainer.sample(5, seed=0)
    assert samples.shape == (5, 2)
    assert np.all(np.isfinite(samples))


def test_mean_flow_trainer_pure_two_time_drift_smoke() -> None:
    """EN: pmf_weight=0 trains only the drift term and has zero pMF loss.
    CN: pmf_weight=0 只训练漂移项，pMF 损失为零。"""
    drift = MeanFlowDriftConfig(
        weight=1.0,
        pair_mode="IntermediateMultiDrift",
        batch_size=8,
        group_size=4,
        positives=8,
        field_config=LaplacianDriftConfig(temperatures=(0.1,)),
        warmup_steps=0,
    )
    config = MeanFlowTrainerConfig(
        batch_size=8,
        lr=1e-2,
        log_every=1,
        prediction="x",
        pmf_weight=0.0,
        grad_clip=1.0,
        drift=drift,
    )
    trainer = MeanFlowTrainer(_model(), config, device="cpu")
    result = trainer.fit(
        _dataset(),
        None,
        steps=2,
        seed=0,
        batch_size=8,
        device="cpu",
    )
    assert np.isfinite(result.final_loss)
    assert result.metrics["pmf_loss"] == 0.0
    assert np.isfinite(result.metrics["drift_loss"])
    assert trainer.sample(5, seed=0).shape == (5, 2)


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
    """EN: the config loader accepts the mean_flow trainer kind and a nested drift config.
    CN: 配置加载器接受 mean_flow 训练器类型与嵌套 drift 配置。"""
    from flow_matching.hydra_config import _trainer_from_raw

    trainer = _trainer_from_raw(
        {"kind": "mean_flow", "prediction": "u", "batch_size": 4}
    )
    assert isinstance(trainer, MeanFlowTrainerConfig)
    assert trainer.prediction == "u"

    loaded = _trainer_from_raw(
        {
            "kind": "mean_flow",
            "batch_size": 4,
            "sampler": {
                "kind": "logit_normal",
                "logit_mean": -0.4,
                "logit_std": 1.0,
                "off_diagonal_prob": 0.25,
            },
            "drift": {
                "weight": 0.2,
                "pair_mode": "corner",
                "batch_size": 8,
                "group_size": 4,
                "positives": 4,
                "field_config": {"kind": "laplacian", "temperatures": [0.1]},
                "sampler": {"kind": "uniform", "off_diagonal_prob": 1.0},
            },
        }
    )
    assert isinstance(loaded, MeanFlowTrainerConfig)
    assert isinstance(loaded.sampler, TimeSamplerConfig)
    assert loaded.sampler.logit_mean == -0.4
    assert isinstance(loaded.drift, MeanFlowDriftConfig)
    assert isinstance(loaded.drift.field_config, LaplacianDriftConfig)
    assert loaded.drift.field_config.temperatures == (0.1,)
    assert loaded.drift.sampler.kind == "uniform"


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
