"""EN: invariants for the Level 0 gate generators, streams and exact pairing. CN: Level 0 gate 生成器、流与精确配对的单元测试。"""

from __future__ import annotations

import numpy as np
import torch

from experiments.studies.flow_matching_headroom import level0_gate as gate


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
