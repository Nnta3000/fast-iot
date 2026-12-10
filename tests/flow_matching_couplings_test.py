"""Coupling, sampling and plan-validity tests.

EN: Coupling, sampling and plan-validity tests: same-seed determinism for every arm,
one-column-per-row sampling, valid OT couplings, stop-grad MAC pairs, a differentiable learned
plan, and clear factory errors for missing training artefacts.
CN: 耦合、采样与计划合法性测试。
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pytest
import torch
from torch import nn

from flow_matching.config import CouplingConfig, PlanSolver
from flow_matching.contracts import Coupling, CouplingContext, PairBatch
from flow_matching.couplings import (
    FixedRandomCoupling,
    GlobalOTCoupling,
    IndependentCoupling,
    LearnedCostCoupling,
    MACCoupling,
    MACTopKCoupling,
    OTPoolCoupling,
    ReflowCoupling,
    TeacherBank,
    TeacherRoutedCoupling,
    build_coupling,
    sample_columns,
    sample_pairs,
    sample_rows,
)


class _LinearVelocity(nn.Module):
    """EN: deterministic float32 velocity used by the MAC arms in these tests. CN: 本文件 MAC 臂使用的确定性 float32 速度场。"""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(17)
        self.weight = nn.Parameter(torch.randn(dimension, dimension, generator=generator) * 0.2)
        self.bias = nn.Parameter(torch.randn(dimension, generator=generator) * 0.1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """EN: `v(x,t) = x W^T + b + t`. CN: 速度场。"""
        return x @ self.weight.T + self.bias + t[:, None]


class _ScaleCost(nn.Module):
    """EN: a one-parameter cost network, so the learned plan's gradient is unambiguous.

    CN: 单参数代价网络，便于明确检查学习计划的梯度。
    """

    def __init__(self) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: squared distances times a positive learnable scale. CN: 平方距离乘以正的可学习尺度。"""
        return ((x0[:, None, :] - x1[None, :, :]) ** 2).sum(dim=-1) * torch.exp(self.log_scale)


def _pools(
    size: int = 16,
    dimension: int = 3,
    *,
    seed: int = 0,
    offset: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EN: two float32 pools with a fixed seed. CN: 固定种子的两个 float32 池。"""
    generator = torch.Generator().manual_seed(seed)
    x0 = torch.randn(size, dimension, generator=generator) + offset
    x1 = torch.randn(size, dimension, generator=generator) + offset
    return x0, x1


def _context(
    x0: torch.Tensor,
    x1: torch.Tensor,
    *,
    model: nn.Module | None = None,
    step: int = 0,
    seed: int = 0,
) -> CouplingContext:
    """EN: one CPU coupling context. CN: 一个 CPU 耦合上下文。"""
    return CouplingContext(
        x0_pool=x0,
        x1_pool=x1,
        model=model,
        step=step,
        rng=np.random.default_rng(seed),
        device=torch.device("cpu"),
    )


def _bank() -> TeacherBank:
    """EN: a small fixed teacher bank. CN: 一个小型固定 teacher bank。"""
    generator = torch.Generator().manual_seed(23)
    return TeacherBank(
        x0=torch.randn(24, 3, generator=generator),
        x1=torch.randn(24, 3, generator=generator),
    )


_MODEL = _LinearVelocity(3)
_BANK = _bank()

_COUPLING_FACTORIES: tuple[tuple[str, Callable[[], Coupling]], ...] = (
    ("independent", IndependentCoupling),
    ("fixed_random", FixedRandomCoupling),
    ("ot_pool_emd", lambda: OTPoolCoupling(pool=16, solver="emd")),
    ("ot_pool_sinkhorn", lambda: OTPoolCoupling(pool=16, solver="sinkhorn")),
    ("global_ot", GlobalOTCoupling),
    ("mac_emd", lambda: MACCoupling(reg=0.5, plan="emd", warmup=0, lam=0.1)),
    ("mac_sinkhorn", lambda: MACCoupling(reg=0.5, plan="sinkhorn", warmup=0, lam=0.1)),
    ("teacher_routed", lambda: TeacherRoutedCoupling(_BANK)),
    ("reflow", lambda: ReflowCoupling(_BANK)),
    ("learned_cost", lambda: LearnedCostCoupling(_ScaleCost(), reg=0.5, iters=30)),
)

_Case = tuple[str, Callable[[], Coupling]]


def _cases() -> list[_Case]:
    """EN: fresh factories for every arm, so stateful couplings do not leak between tests.

    CN: 每条臂的新鲜工厂，避免有状态耦合在测试之间泄漏。
    """
    return list(_COUPLING_FACTORIES)


def test_sample_columns_returns_one_column_per_row() -> None:
    """EN: the return length is the number of plan rows and every entry is a valid column.

    CN: 返回长度等于计划行数，且每项都是合法的列下标。
    """
    plan = np.array(
        [
            [0.7, 0.3, 0.0],
            [0.0, 0.5, 0.5],
            [0.2, 0.0, 0.8],
        ],
        dtype=np.float64,
    )
    columns = sample_columns(plan, np.random.default_rng(0))
    assert columns.shape == (3,)
    assert np.issubdtype(columns.dtype, np.integer)
    assert columns.min() >= 0 and columns.max() < 3
    assert columns[0] != 2
    assert columns[1] != 0
    assert columns[2] != 1


def test_sample_columns_follows_the_row_conditional() -> None:
    """EN: a 90/10 row produces about 90% first columns, so sampling is not uniform over columns.

    CN: 90/10 的行约产生 90% 的第一列，说明采样不是对列均匀。
    """
    plan = np.array([[0.9, 0.1]], dtype=np.float64)
    draws = np.array([sample_columns(plan, np.random.default_rng(seed))[0] for seed in range(2000)])
    assert np.mean(draws == 0) == pytest.approx(0.9, abs=0.05)


def test_sample_pairs_uses_distinct_rows_and_valid_columns() -> None:
    """EN: `count` rows are distinct and each column has positive mass in its row.

    CN: `count` 个行互不相同，且每个列在该行上的质量为正。
    """
    generator = np.random.default_rng(3)
    plan = generator.random((9, 6))
    plan[plan < 0.5] = 0.0
    plan[plan.sum(axis=1) == 0.0, 0] = 0.1
    plan[:, 0] = np.maximum(plan[:, 0], 0.1)  # keep column 0 reachable from every row
    rows, columns = sample_pairs(plan, np.random.default_rng(4), 5)
    assert rows.shape == (5,)
    assert columns.shape == (5,)
    assert len(set(rows.tolist())) == 5
    assert np.all(plan[rows, columns] > 0.0)
    assert columns.max() < 6


def test_sample_pairs_uses_every_row_when_count_equals_the_side() -> None:
    """EN: `count == m` is a permutation of the rows, not a sample with replacement.

    CN: `count == m` 是行的置换，不是有放回抽样。
    """
    plan = np.full((7, 7), 1.0 / 7.0)
    rows, columns = sample_pairs(plan, np.random.default_rng(5), 7)
    assert sorted(rows.tolist()) == list(range(7))
    assert columns.shape == (7,)


def test_sample_rows_modes() -> None:
    """EN: without replacement is distinct and bounded; with replacement allows `count > n`.

    CN: 不放回时下标互异且有界；有放回时允许 `count > n`。
    """
    distinct = sample_rows(5, 5, np.random.default_rng(0))
    assert sorted(distinct.tolist()) == [0, 1, 2, 3, 4]
    repeated = sample_rows(3, 20, np.random.default_rng(0), replace=True)
    assert repeated.shape == (20,)
    assert repeated.min() >= 0 and repeated.max() < 3
    with pytest.raises(ValueError, match="distinct"):
        sample_rows(3, 4, np.random.default_rng(0))


def test_sampling_rejects_invalid_plans() -> None:
    """EN: rank, sign, finiteness, empty rows and oversized batches all fail clearly.

    CN: 维数、符号、有限性、空行与过大批次都以明确错误失败。
    """
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="2-D"):
        sample_columns(np.ones((2, 2, 2)), rng)
    with pytest.raises(ValueError, match="non-negative"):
        sample_columns(np.array([[1.0, -0.1]]), rng)
    with pytest.raises(ValueError, match="non-finite"):
        sample_columns(np.array([[1.0, np.nan]]), rng)
    with pytest.raises(ValueError, match="positive mass"):
        sample_columns(np.array([[0.0, 0.0], [1.0, 0.0]]), rng)
    with pytest.raises(ValueError, match="distinct"):
        sample_pairs(np.ones((3, 3)), rng, 4)


def test_every_coupling_returns_a_pair_batch() -> None:
    """EN: every arm satisfies the `Coupling` protocol and returns a shaped `PairBatch`.

    CN: 每条臂都满足 `Coupling` 协议并返回形状正确的 `PairBatch`。
    """
    x0, x1 = _pools()
    for name, factory in _cases():
        coupling = factory()
        assert isinstance(coupling, Coupling), name
        batch = coupling.pairs(_context(x0, x1, model=_MODEL, seed=5), batch_size=8)
        assert isinstance(batch, PairBatch), name
        assert batch.x0.shape == (8, 3), name
        assert batch.x1.shape == (8, 3), name
        assert batch.x0.dtype == torch.float32, name
        assert batch.x1.dtype == torch.float32, name
        assert all(isinstance(value, float) for value in batch.info.values()), name


def test_same_seed_gives_the_same_pairs() -> None:
    """EN: with identical pools and a freshly seeded RNG, every arm selects identical pairs.

    CN: 池相同且 RNG 以相同种子重新初始化时，每条臂都选出相同的配对。
    """
    x0, x1 = _pools()
    for name, factory in _cases():
        first = factory().pairs(_context(x0, x1, model=_MODEL, seed=7), batch_size=8)
        second = factory().pairs(_context(x0, x1, model=_MODEL, seed=7), batch_size=8)
        assert torch.equal(first.x0, second.x0), name
        assert torch.equal(first.x1, second.x1), name


@pytest.mark.parametrize("solver", ["emd", "sinkhorn"])
def test_ot_pool_plan_is_a_valid_coupling(solver: PlanSolver) -> None:
    """EN: the pool plan has uniform row and column marginals and non-negative mass.

    CN: 池计划的行、列边际均为均匀分布，且质量非负。
    """
    x0, x1 = _pools(12, seed=9)
    coupling = OTPoolCoupling(pool=12, solver=solver)
    plan = coupling.plan(x0, x1)
    assert plan.shape == (12, 12)
    assert np.all(plan >= 0.0)
    np.testing.assert_allclose(plan.sum(axis=1), np.full(12, 1.0 / 12.0), atol=1.0e-5)
    np.testing.assert_allclose(plan.sum(axis=0), np.full(12, 1.0 / 12.0), atol=1.0e-5)


def test_ot_pool_draws_a_fresh_subpool() -> None:
    """EN: the configured pool size bounds the fresh sub-pool, not the full context pool.

    CN: 配置的池规模限制的是新子池，而不是完整上下文池。
    """
    x0, x1 = _pools(20, seed=18)
    coupling = OTPoolCoupling(pool=8, solver="emd")
    batch = coupling.pairs(_context(x0, x1, seed=19), batch_size=6)
    assert batch.info["pool"] == 8.0
    assert batch.x0.shape == (6, 3)


def test_global_ot_freezes_the_first_pools_and_plan() -> None:
    """EN: after the first call, later pools are ignored and the cached plan stays a coupling.

    CN: 首次调用之后，后续池被忽略，缓存计划仍是合法耦合。
    """
    x0, x1 = _pools(12, seed=10)
    later_x0, later_x1 = _pools(12, seed=11, offset=1000.0)
    coupling = GlobalOTCoupling()
    coupling.pairs(_context(x0, x1, seed=1), batch_size=6)
    plan = coupling.plan(x0, x1)
    batch = coupling.pairs(_context(later_x0, later_x1, seed=2), batch_size=6)
    assert float(batch.x0.max()) < 1000.0
    assert float(batch.x1.max()) < 1000.0
    np.testing.assert_allclose(plan.sum(axis=1), np.full(12, 1.0 / 12.0), atol=1.0e-7)
    np.testing.assert_allclose(plan.sum(axis=0), np.full(12, 1.0 / 12.0), atol=1.0e-7)


def test_fixed_random_keeps_one_permutation_and_frozen_pools() -> None:
    """EN: the mapping is fixed after initialisation even when the context supplies new pools.

    Two calls with the same fresh RNG seed therefore return the same pairs, and both endpoints come
    from the first-seen pools rather than the shifted ones.

    CN: 初始化后映射固定，即使上下文给出新池。因此用相同的新鲜 RNG 种子调用两次会返回相同配对，且两个端点
    都来自首次见到的池，而不是平移后的池。
    """
    x0, x1 = _pools(12, seed=12)
    later_x0, later_x1 = _pools(12, seed=13, offset=1000.0)
    coupling = FixedRandomCoupling()
    coupling.pairs(_context(x0, x1, seed=1), batch_size=6)
    first = coupling.pairs(_context(later_x0, later_x1, seed=2), batch_size=6)
    second = coupling.pairs(_context(later_x0, later_x1, seed=2), batch_size=6)
    assert torch.equal(first.x0, second.x0)
    assert torch.equal(first.x1, second.x1)
    assert float(first.x0.max()) < 1000.0
    assert float(first.x1.max()) < 1000.0


def test_reflow_returns_identity_teacher_pairs() -> None:
    """EN: each returned pair is the bank row `(z, T(z))` with the same index; no OT is applied.

    CN: 每个返回的配对都是同一 index 的 bank 行 `(z, T(z))`；不做 OT。
    """
    bank = _bank()
    coupling = ReflowCoupling(bank)
    x0, x1 = _pools()
    batch = coupling.pairs(_context(x0, x1, seed=14), batch_size=8)
    for position in range(8):
        matches = torch.nonzero((bank.x0 == batch.x0[position]).all(dim=1)).flatten()
        assert matches.numel() == 1
        assert torch.equal(bank.x1[int(matches[0])], batch.x1[position])


def test_teacher_routed_uses_bank_noise_and_real_targets() -> None:
    """EN: routed OT returns bank noise paired to target-pool data, never teacher endpoints.

    CN: 路由 OT 返回 bank 噪声与目标池数据的配对，绝不返回 teacher 端点。
    """
    bank = _bank()
    coupling = TeacherRoutedCoupling(bank)
    x0, x1 = _pools()
    batch = coupling.pairs(_context(x0, x1, seed=15), batch_size=8)
    for position in range(8):
        assert any(torch.equal(row, batch.x0[position]) for row in bank.x0)
        assert any(torch.equal(row, batch.x1[position]) for row in x1)
        assert not any(torch.equal(row, batch.x1[position]) for row in bank.x1)


def test_learned_cost_plan_is_differentiable_and_pairs_are_stop_grad() -> None:
    """EN: `plan()` keeps the graph to the cost network; `pairs()` returns detached hard pairs.

    CN: `plan()` 保留到代价网络的图；`pairs()` 返回 detach 的硬配对。
    """
    x0, x1 = _pools(10, seed=16)
    cost = _ScaleCost()
    coupling = LearnedCostCoupling(cost, reg=0.2, iters=50)
    plan = coupling.plan(x0, x1)
    assert plan.shape == (10, 10)
    assert plan.requires_grad
    np.testing.assert_allclose(
        plan.detach().sum(dim=1).numpy(), np.full(10, 0.1), atol=1.0e-3
    )
    weights = torch.arange(100, dtype=plan.dtype).reshape(10, 10)
    loss = (plan * weights).sum()
    loss.backward()
    assert cost.log_scale.grad is not None
    assert abs(float(cost.log_scale.grad.detach())) > 1.0e-9
    batch = coupling.pairs(_context(x0, x1, seed=17), batch_size=5)
    assert batch.info["pool"] == 10.0
    assert not batch.x0.requires_grad
    assert not batch.x1.requires_grad
    assert batch.x1.grad_fn is None


def test_build_coupling_constructs_the_configurable_arms() -> None:
    """EN: every kind whose dependencies fit a config builds; teacher/learned accept explicit deps.

    CN: 依赖可由配置描述的 kind 都能构造；teacher/learned 接受显式依赖。
    """
    for kind in ("independent", "fixed_random", "ot_pool", "global_ot", "mac"):
        coupling = build_coupling(CouplingConfig(kind=kind))
        assert isinstance(coupling, Coupling), kind
    teacher = _bank()
    assert isinstance(build_coupling(CouplingConfig(kind="teacher_routed"), teacher=teacher), Coupling)
    assert isinstance(build_coupling(CouplingConfig(kind="reflow"), teacher=teacher), Coupling)
    learned = build_coupling(CouplingConfig(kind="learned_cost"), cost=_ScaleCost())
    assert isinstance(learned, LearnedCostCoupling)


def test_build_coupling_reports_missing_dependencies() -> None:
    """EN: a missing teacher bank or cost network raises with the dependency name, not a silent fallback.

    CN: 缺少 teacher bank 或代价网络时，错误信息点明依赖，而不是静默降级。
    """
    with pytest.raises(ValueError, match="teacher bank"):
        build_coupling(CouplingConfig(kind="teacher_routed"))
    with pytest.raises(ValueError, match="teacher bank"):
        build_coupling(CouplingConfig(kind="reflow"))
    with pytest.raises(ValueError, match="cost model"):
        build_coupling(CouplingConfig(kind="learned_cost"))


def test_couplings_reject_a_bad_batch_or_pool_size() -> None:
    """EN: batch and pool validation fails early with a named source. CN: 批次与池校验尽早失败并指明来源。"""
    x0, x1 = _pools(8)
    with pytest.raises(ValueError, match="batch_size"):
        IndependentCoupling().pairs(_context(x0, x1), batch_size=0)
    with pytest.raises(ValueError, match="target pool"):
        IndependentCoupling().pairs(_context(x0, x1), batch_size=9)
    with pytest.raises(ValueError, match="MAC pool"):
        MACCoupling(pool=None).pairs(_context(x0, x1, model=_MODEL), batch_size=9)
    with pytest.raises(ValueError, match="MAC pool"):
        MACCoupling(pool=4).pairs(_context(x0, x1, model=_MODEL), batch_size=5)
    with pytest.raises(ValueError, match="velocity model"):
        MACCoupling().pairs(_context(x0, x1, model=None), batch_size=4)


def test_mac_topk_weights_the_lowest_error_pairs() -> None:
    """EN: top-k keeps every base pair, weights the best fraction by 1+lam, and excludes none.
    CN: top-k 保留全部基础配对，最优的一部分权重为 1+lam，不删除任何配对。"""
    x0, x1 = _pools(12)
    context = _context(x0, x1, model=_MODEL, seed=11)
    batch = MACTopKCoupling(top_fraction=0.25, lam=0.5).pairs(context, batch_size=12)
    assert batch.x0.shape[0] == 12
    assert batch.weights is not None
    assert int((batch.weights > 1.0).sum()) == 3
    assert float(batch.weights.min()) == 1.0
    assert float(batch.weights.max()) == 1.5
