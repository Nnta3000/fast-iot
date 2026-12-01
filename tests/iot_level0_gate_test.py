"""EN: invariants for the Level 0 gate generators, streams and exact pairing. CN: Level 0 gate 生成器、流与精确配对的单元测试。"""

from __future__ import annotations

import numpy as np
import torch

from experiments.studies.flow_matching_headroom import level0_gate as gate
from experiments.studies.flow_matching_headroom import level0_metrics as metrics
from experiments.studies.flow_matching_headroom import level0_section4 as section4


def test_targets_are_finite_and_in_support() -> None:
    """EN: every generator returns finite 2-D points; the checkerboard stays in [-2,2]^2. CN: 生成器有限且棋盘在范围内。"""
    for name in gate.TARGETS:
        points = gate.target(name, 512, 7)
        assert points.shape == (512, 2)
        assert np.isfinite(points).all()
    board = gate.target("checkerboard4", 2048, 7)
    assert board.min() >= -2.0 and board.max() <= 2.0


def test_streams_partition_one_pool_per_block(monkeypatch) -> None:
    """EN: one 1024-point data pool per block, with 1024 distinct data indices. CN: 每个 block 一个 1024 数据池，索引互不相同。"""
    monkeypatch.setattr(gate, "STEPS", 8)
    streams = gate.make_streams("checkerboard4", 0)
    assert streams.noise.shape == (2, gate.POOL, 2)
    assert streams.data.shape == (2, gate.POOL)
    assert streams.time.shape == (2, gate.POOL, 1)
    for block in range(2):
        assert np.unique(streams.data[block]).size == gate.POOL
    data = gate.target("checkerboard4", gate.TRAIN_POINTS, 10001)
    x0, x1, t = gate._step_batch(streams, data, 0)
    assert x0.shape == (gate.BATCH, 2) and x1.shape == (gate.BATCH, 2) and t.shape == (gate.BATCH, 1)


def test_exact_w2_is_a_permutation() -> None:
    """EN: exact OT on a generic batch returns a permutation, not a fractional plan. CN: 一般批次上的精确 OT 返回置换。"""
    torch.manual_seed(0)
    x0 = torch.randn(16, 2)
    x1 = torch.randn(16, 2)
    coupled_x0, coupled_x1 = gate._W2()(0, x0, x1)
    assert torch.equal(coupled_x0, x0)
    rows = {tuple(row) for row in coupled_x1.tolist()}
    assert len(rows) == 16


def test_floor_is_positive() -> None:
    """EN: the finite-sample floor is a positive distance. CN: 有限样本 floor 为正。"""
    for name in gate.TARGETS:
        assert gate._floor(name) > 0.0


def test_structural_metrics_on_real_samples() -> None:
    """EN: real samples are nearly fully in-support and cover all modes. CN: 真实样本几乎全在支持内且覆盖所有模态。"""
    for name in metrics.TARGETS:
        points = metrics.target(name, metrics.GENERATED, 40001)
        in_support, coverage, covered = metrics.support(points, name)
        assert in_support > 0.98, (name, in_support)
        assert coverage > 0.98, (name, coverage)
        assert covered == metrics.MODE_COUNT[name]
        assert metrics.floor(name, "exact_w2") > 0.0
        assert metrics.floor(name, "sliced_w2") > 0.0


def test_checkerboard_support_rejects_a_white_square_centre() -> None:
    """EN: a point in a white square is outside the checkerboard support. CN: 白格中心不在支持内。"""
    point = np.asarray([[-1.5, -0.5]], dtype=np.float64)  # cell (0, 2): white
    in_support, coverage, covered = metrics.support(point, "checkerboard4")
    assert in_support == 0.0 and coverage == 0.0 and covered == 0


def test_learned_costs_start_at_w2() -> None:
    """EN: linear and residual-MLP costs are exactly squared Euclidean at initialisation. CN: 初始时线性与 MLP 代价都等于平方欧氏。"""
    torch.manual_seed(0)
    x0 = torch.randn(8, 2)
    x1 = torch.randn(8, 2)
    reference = ((x0[:, None, :] - x1[None, :, :]) ** 2).sum(-1)
    assert torch.allclose(section4.LinearCost()(x0, x1), reference)
    assert torch.allclose(section4.MlpCost()(x0, x1), reference)


def test_learned_sinkhorn_is_normalised() -> None:
    """EN: the differentiable Sinkhorn plan has unit mass. CN: 可微 Sinkhorn 计划总质量为 1。"""
    torch.manual_seed(0)
    plan = section4._sinkhorn_grad(torch.randn(16, 16), rel_reg=0.1, iters=50)
    assert torch.isfinite(plan).all()
    assert abs(float(plan.sum()) - 1.0) < 1e-2
