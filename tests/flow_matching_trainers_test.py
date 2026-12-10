"""Tests for `flow_matching.trainers`.

EN: These tests use local dummy components (`TinyVelocity`, `RingDataset`, `DummyCoupling`) so
the trainers are testable before the other areas land. They cover: a short 2-D fit that lowers the
loss, sampler shapes/determinism, checkpoint round-trip, weighted losses, and the learned-cost
path's gradient.

CN: 测试使用本地哑组件（`TinyVelocity`、`RingDataset`、`DummyCoupling`），因此训练器在其他
子包完成前即可测试。覆盖：短 2-D 训练使损失下降、采样器形状/确定性、检查点往返、加权损失、
以及学习代价路径的梯度。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Float
from torch import nn

from flow_matching.config import (
    CFMTrainerConfig,
    DatasetSpec,
    LearnedCostTrainerConfig,
    TrainerConfig,
    WeightedCFMTrainerConfig,
)
from flow_matching.couplings.learned import sinkhorn_plan_torch
from flow_matching.contracts import CouplingContext, PairBatch, TrainHook, TrainStats
from flow_matching.trainers import (
    CFMTrainer,
    EMA,
    LearnedCostTrainer,
    WeightedCFMTrainer,
    build_trainer,
    cfm_loss,
    resolve_device,
    sample_flow,
)
from flow_matching.trainers.base import validate_weights


class TinyVelocity(nn.Module):
    """EN: a small time-conditioned MLP on 2-D points. CN: 2-D 点上带时间条件的小 MLP。"""

    def __init__(self, dim: int = 2, hidden: int = 32) -> None:
        super().__init__()
        self.dim = int(dim)
        self.net = nn.Sequential(
            nn.Linear(self.dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.dim),
        )

    def forward(
        self,
        x: Float[torch.Tensor, "b d"],
        t: Float[torch.Tensor, " b"],
    ) -> Float[torch.Tensor, "b d"]:
        if t.shape != (x.shape[0],):
            raise ValueError(f"t must have shape ({x.shape[0]},), got {tuple(t.shape)}")
        return self.net(torch.cat([x, t[:, None]], dim=1))


class RingDataset:
    """EN: a noisy unit circle, deterministic per seed. CN: 带噪声的单位圆，按种子确定。"""

    def __init__(self, *, dim: int = 2, n_train: int = 96, seed: int = 0) -> None:
        if dim != 2:
            raise ValueError("the test dataset is two-dimensional")
        self.spec = DatasetSpec(kind="two_moons", dim=dim, n_train=n_train, n_eval=64, seed=seed)

    def sample(
        self,
        n: int,
        *,
        split: str,
        rng: np.random.Generator,
    ) -> Float[np.ndarray, "n d"]:
        if split not in ("train", "eval"):
            raise ValueError(f"unknown split {split!r}")
        angle = rng.uniform(0.0, 2.0 * np.pi, size=n)
        radius = 1.0 + 0.05 * rng.normal(size=n)
        points = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        return np.asarray(points, dtype=np.float32)


class DummyCoupling:
    """EN: a fixed candidate-pair sampler with optional weights. CN: 可带权重的固定候选配对采样器。"""

    name = "dummy"

    def __init__(self, weights: torch.Tensor | None = None) -> None:
        self.weights = weights

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        rows = context.rng.integers(0, context.x0_pool.shape[0], size=batch_size)
        cols = context.rng.integers(0, context.x1_pool.shape[0], size=batch_size)
        x0 = context.x0_pool[torch.as_tensor(rows, device=context.x0_pool.device)]
        x1 = context.x1_pool[torch.as_tensor(cols, device=context.x1_pool.device)]
        weights = None if self.weights is None else self.weights.to(context.device)
        return PairBatch(x0=x0, x1=x1, weights=weights, info={"dummy": 1.0})


class QuadraticPairCost(nn.Module):
    """EN: a learnable diagonal ground cost returning a `(b, b)` matrix. CN: 可学习的对角 ground cost，返回 `(b, b)` 矩阵。"""

    def __init__(self, dim: int = 2) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        x0: Float[torch.Tensor, "b d"],
        x1: Float[torch.Tensor, "b d"],
    ) -> Float[torch.Tensor, "b b"]:
        difference = x0[:, None, :] - x1[None, :, :]
        scale = torch.exp(self.log_scale)
        return ((difference * scale) ** 2).sum(dim=-1)


def _model(seed: int) -> TinyVelocity:
    torch.manual_seed(seed)
    return TinyVelocity(hidden=32)


def _recorder(store: list[TrainStats]) -> TrainHook:
    """EN: a hook that appends each logged step to `store`. CN: 将每个记录步追加到 `store` 的钩子。"""

    def hook(stats: TrainStats) -> None:
        store.append(stats)

    return hook


def _one_step_loss(
    coupling: DummyCoupling,
    *,
    seed: int,
    trainer_class: type[CFMTrainer] = CFMTrainer,
    weight_lambda: float = 0.0,
) -> float:
    config = (
        WeightedCFMTrainerConfig(
            lr=1.0e-2, batch_size=8, log_every=1, weight_lambda=weight_lambda
        )
        if trainer_class is WeightedCFMTrainer
        else CFMTrainerConfig(lr=1.0e-2, batch_size=8, log_every=1)
    )
    trainer = trainer_class(_model(seed), config, device="cpu")
    stats: list[TrainStats] = []
    trainer.fit(
        RingDataset(n_train=64),
        coupling,
        steps=1,
        seed=seed,
        batch_size=8,
        device="cpu",
        hooks=[_recorder(stats)],
    )
    return stats[0].loss


# --------------------------------------------------------------------------- fit and sample


def test_cfm_fit_lowers_loss_and_logs_through_hooks() -> None:
    trainer = CFMTrainer(
        _model(0),
        CFMTrainerConfig(lr=1.0e-2, batch_size=16, log_every=10),
        device="cpu",
    )
    stats: list[TrainStats] = []
    result = trainer.fit(
        RingDataset(n_train=96),
        DummyCoupling(),
        steps=60,
        seed=0,
        batch_size=16,
        device="cpu",
        hooks=[_recorder(stats)],
    )
    losses = [stat.loss for stat in stats]
    assert result.steps == 60
    assert len(result.history) == 6
    assert len(stats) == 6
    assert [stat.step for stat in stats] == [10, 20, 30, 40, 50, 60]
    assert all(math.isfinite(loss) for loss in losses)
    assert all(stat.lr == pytest.approx(1.0e-2) for stat in stats)
    assert all(stat.grad_norm > 0.0 for stat in stats)
    assert all(stat.extra["batch"] == 16.0 for stat in stats)
    assert all(stat.extra["dummy"] == 1.0 for stat in stats)
    assert losses[-1] < losses[0] * 0.99
    assert result.final_loss == pytest.approx(losses[-1])
    assert result.metrics["final_loss"] == pytest.approx(losses[-1])


def test_fit_logs_the_final_partial_interval() -> None:
    trainer = CFMTrainer(_model(12), CFMTrainerConfig(lr=1.0e-2, batch_size=8, log_every=10), device="cpu")
    stats: list[TrainStats] = []
    result = trainer.fit(
        RingDataset(n_train=32),
        DummyCoupling(),
        steps=3,
        seed=0,
        batch_size=8,
        device="cpu",
        hooks=[_recorder(stats)],
    )
    assert [stat.step for stat in result.history] == [3]
    assert [stat.step for stat in stats] == [3]
    assert result.steps == 3


def test_sample_shapes_determinism_and_sampler_validation() -> None:
    trainer = CFMTrainer(_model(1), CFMTrainerConfig(lr=5.0e-3), device="cpu")
    trainer.fit(
        RingDataset(n_train=64),
        DummyCoupling(),
        steps=5,
        seed=1,
        batch_size=8,
        device="cpu",
    )
    first = trainer.sample(7, steps=4, seed=3, sampler="euler")
    second = trainer.sample(7, steps=4, seed=3, sampler="euler")
    assert first.shape == (7, 2)
    assert np.allclose(first, second)
    rk4 = trainer.sample(5, steps=2, seed=1, sampler="rk4")
    assert rk4.shape == (5, 2)
    with pytest.raises(ValueError, match="unknown sampler"):
        trainer.sample(2, steps=1, sampler="bogus")  # type: ignore[arg-type]


def test_sample_before_fit_raises() -> None:
    trainer = CFMTrainer(TinyVelocity(), CFMTrainerConfig(), device="cpu")
    with pytest.raises(RuntimeError, match="fit"):
        trainer.sample(2)


def test_sample_flow_matches_trainer_sample() -> None:
    trainer = CFMTrainer(_model(2), CFMTrainerConfig(), device="cpu")
    trainer.fit(
        RingDataset(n_train=32),
        DummyCoupling(),
        steps=2,
        seed=2,
        batch_size=4,
        device="cpu",
    )
    direct = sample_flow(trainer.eval_ema.model, dim=2, n=3, steps=3, seed=9, device="cpu")
    via_trainer = trainer.sample(3, steps=3, seed=9)
    assert np.allclose(direct, via_trainer)


# --------------------------------------------------------------------------- checkpoint


def test_checkpoint_round_trip_restores_model_ema_and_step(tmp_path: Path) -> None:
    config = CFMTrainerConfig(lr=5.0e-3, batch_size=8, log_every=1, ema_decay=0.9)
    trainer = CFMTrainer(_model(3), config, device="cpu")
    trainer.fit(
        RingDataset(n_train=64),
        DummyCoupling(),
        steps=5,
        seed=1,
        batch_size=8,
        device="cpu",
    )
    baseline = trainer.sample(6, steps=3, seed=2)
    trainer.save(tmp_path)

    restored = CFMTrainer(TinyVelocity(hidden=32), config, device="cpu")
    restored.load(tmp_path)
    assert restored._step == 5
    assert np.allclose(restored.sample(6, steps=3, seed=2), baseline)
    for original, loaded in zip(trainer.model.parameters(), restored.model.parameters()):
        assert torch.equal(original.detach(), loaded.detach())

    continued = restored.fit(
        RingDataset(n_train=64),
        DummyCoupling(),
        steps=2,
        seed=1,
        batch_size=8,
        device="cpu",
    )
    assert continued.steps == 7
    assert [stat.step for stat in continued.history] == [6, 7]


def test_load_missing_checkpoint_raises(tmp_path: Path) -> None:
    trainer = CFMTrainer(TinyVelocity(), CFMTrainerConfig(), device="cpu")
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        trainer.load(tmp_path)


# --------------------------------------------------------------------------- weights


def test_cfm_loss_weighted_formula() -> None:
    prediction = torch.zeros(4, 2)
    target = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    per_pair = torch.tensor([0.5, 2.0, 4.5, 8.0])
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
    expected = float((weights * per_pair).sum() / weights.sum())
    assert float(cfm_loss(prediction, target, weights=weights)) == pytest.approx(expected)
    assert float(cfm_loss(prediction, target)) == pytest.approx(float(per_pair.mean()))
    ones = torch.ones(4)
    assert float(cfm_loss(prediction, target, weights=ones)) == pytest.approx(
        float(per_pair.mean())
    )


def test_validate_weights_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="1-D"):
        validate_weights(torch.ones(2, 2))
    with pytest.raises(ValueError, match="non-negative"):
        validate_weights(torch.tensor([1.0, -1.0]))
    with pytest.raises(ValueError, match="at least one"):
        validate_weights(torch.zeros(2))
    with pytest.raises(ValueError, match="finite"):
        validate_weights(torch.tensor([1.0, float("nan")]))


def test_zero_weights_exclude_pairs() -> None:
    prediction = torch.zeros(4, 2)
    target = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    per_pair = torch.tensor([0.5, 2.0, 4.5, 8.0])
    weights = torch.tensor([1.0, 0.0, 1.0, 0.0])
    expected = float((per_pair[0] + per_pair[2]) / 2.0)
    assert float(cfm_loss(prediction, target, weights=weights)) == pytest.approx(expected)


def test_weights_change_the_loss_and_lambda_mixes() -> None:
    batch = 8
    plain = _one_step_loss(DummyCoupling(), seed=4)
    uniform = _one_step_loss(
        DummyCoupling(weights=torch.ones(batch)),
        seed=4,
        trainer_class=WeightedCFMTrainer,
    )
    skew = _one_step_loss(
        DummyCoupling(weights=torch.linspace(0.1, 2.0, batch)),
        seed=4,
        trainer_class=WeightedCFMTrainer,
    )
    mixed = _one_step_loss(
        DummyCoupling(weights=torch.linspace(0.1, 2.0, batch)),
        seed=4,
        trainer_class=WeightedCFMTrainer,
        weight_lambda=1.0,
    )
    assert uniform == pytest.approx(plain)
    assert abs(skew - plain) > 1.0e-6
    assert mixed == pytest.approx(plain)


def test_weighted_trainer_requires_weights() -> None:
    trainer = WeightedCFMTrainer(_model(5), WeightedCFMTrainerConfig(batch_size=8), device="cpu")
    with pytest.raises(ValueError, match="requires PairBatch.weights"):
        trainer.fit(
            RingDataset(n_train=32),
            DummyCoupling(),
            steps=1,
            seed=0,
            batch_size=8,
            device="cpu",
        )


def test_weighted_trainer_rejects_invalid_weights() -> None:
    for bad in ([0.0] * 8, [1.0] * 7 + [-1.0], [1.0] * 7 + [float("nan")]):
        trainer = WeightedCFMTrainer(_model(6), WeightedCFMTrainerConfig(batch_size=8), device="cpu")
        with pytest.raises(ValueError):
            trainer.fit(
                RingDataset(n_train=32),
                DummyCoupling(weights=torch.tensor(bad)),
                steps=1,
                seed=0,
                batch_size=8,
                device="cpu",
            )


def test_weight_lambda_validation() -> None:
    with pytest.raises(ValueError, match="weight_lambda"):
        WeightedCFMTrainer(
            TinyVelocity(),
            WeightedCFMTrainerConfig(weight_lambda=1.5),
            device="cpu",
        )


# --------------------------------------------------------------------------- learned cost


def test_sinkhorn_plan_is_differentiable() -> None:
    torch.manual_seed(7)
    cost = torch.randn(6, 6, requires_grad=True)
    plan = sinkhorn_plan_torch(cost, reg=0.2, iters=20)
    error = float((plan.sum(dim=1) - 1.0 / plan.shape[0]).detach().abs().sum())
    assert plan.shape == (6, 6)
    assert plan.requires_grad
    assert math.isfinite(error)
    row_sums = plan.sum(dim=1)
    assert torch.allclose(row_sums, torch.full((6,), 1.0 / 6.0), atol=1.0e-2)
    (plan * torch.arange(36, dtype=plan.dtype).reshape(6, 6)).sum().backward()
    assert cost.grad is not None
    assert float(cost.grad.abs().sum()) > 0.0


def test_learned_cost_trains_both_networks() -> None:
    model = _model(8)
    cost = QuadraticPairCost()
    before_velocity = [parameter.detach().clone() for parameter in model.parameters()]
    before_cost = cost.log_scale.detach().clone()
    trainer = LearnedCostTrainer(
        model,
        cost,
        LearnedCostTrainerConfig(
            lr=5.0e-3, cost_lr=5.0e-2, batch_size=8, log_every=1,
            sinkhorn_reg=0.2, sinkhorn_iters=10,
        ),
        device="cpu",
    )
    stats: list[TrainStats] = []
    result = trainer.fit(
        RingDataset(n_train=64),
        DummyCoupling(),
        steps=5,
        seed=2,
        batch_size=8,
        device="cpu",
        hooks=[_recorder(stats)],
    )
    assert result.steps == 5
    assert len(stats) == 5
    assert all(math.isfinite(stat.loss) for stat in stats)
    assert all(math.isfinite(stat.extra["cost_loss"]) for stat in stats)
    assert all(stat.extra["plan_top1"] > 0.0 for stat in stats)
    velocity_moved = any(
        not torch.equal(before, after.detach())
        for before, after in zip(before_velocity, model.parameters())
    )
    assert velocity_moved
    assert not torch.equal(before_cost, cost.log_scale.detach())
    assert cost.log_scale.grad is not None
    assert float(cost.log_scale.grad.abs().sum()) > 0.0


def test_learned_cost_checkpoint_round_trip(tmp_path: Path) -> None:
    config = LearnedCostTrainerConfig(
        lr=1.0e-2, cost_lr=1.0e-2, log_every=1, sinkhorn_reg=0.2, sinkhorn_iters=8
    )
    cost = QuadraticPairCost()
    trainer = LearnedCostTrainer(_model(9), cost, config, device="cpu")
    trainer.fit(
        RingDataset(n_train=32),
        DummyCoupling(),
        steps=3,
        seed=1,
        batch_size=8,
        device="cpu",
    )
    baseline = trainer.sample(4, steps=2, seed=4)
    learned_scale = cost.log_scale.detach().clone()
    trainer.save(tmp_path)

    restored_cost = QuadraticPairCost()
    restored = LearnedCostTrainer(TinyVelocity(hidden=32), restored_cost, config, device="cpu")
    restored.load(tmp_path)
    assert torch.allclose(restored_cost.log_scale, learned_scale)
    assert np.allclose(restored.sample(4, steps=2, seed=4), baseline)


def test_learned_cost_needs_two_candidates() -> None:
    trainer = LearnedCostTrainer(
        _model(10),
        QuadraticPairCost(),
        LearnedCostTrainerConfig(batch_size=1, sinkhorn_reg=0.2, sinkhorn_iters=5),
        device="cpu",
    )
    with pytest.raises(ValueError, match="at least two"):
        trainer.fit(
            RingDataset(n_train=16),
            DummyCoupling(),
            steps=1,
            seed=0,
            batch_size=1,
            device="cpu",
        )


# --------------------------------------------------------------------------- factory and device


def test_build_trainer_registry() -> None:
    cfm = build_trainer(CFMTrainerConfig(), TinyVelocity(), device="cpu")
    assert isinstance(cfm, CFMTrainer) and not isinstance(cfm, WeightedCFMTrainer)
    weighted = build_trainer(
        WeightedCFMTrainerConfig(), TinyVelocity(), device="cpu"
    )
    assert isinstance(weighted, WeightedCFMTrainer)
    with pytest.raises(ValueError, match="cost model"):
        build_trainer(LearnedCostTrainerConfig(), TinyVelocity(), device="cpu")
    learned = build_trainer(
        LearnedCostTrainerConfig(),
        TinyVelocity(),
        device="cpu",
        cost_model=QuadraticPairCost(),
    )
    assert isinstance(learned, LearnedCostTrainer)
    with pytest.raises(ValueError, match="only used by"):
        build_trainer(
            CFMTrainerConfig(),
            TinyVelocity(),
            device="cpu",
            cost_model=QuadraticPairCost(),
        )
    with pytest.raises(TypeError, match="unsupported trainer config"):
        build_trainer(TrainerConfig(kind="cfm"), TinyVelocity(), device="cpu")


def test_resolve_device() -> None:
    resolved = resolve_device("auto")
    assert resolved.type in ("cpu", "cuda")
    assert resolve_device("cpu").type == "cpu"
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            resolve_device("cuda")


def test_ema_tracks_the_source_model() -> None:
    model = _model(11)
    ema = EMA(model, 0.9)
    before = [parameter.detach().clone() for parameter in ema.model.parameters()]
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.5)
    ema.update()
    moved = [
        float((after - start).abs().sum())
        for after, start in zip(ema.model.parameters(), before)
    ]
    assert sum(moved) > 0.0
    assert ema.updates == 1
