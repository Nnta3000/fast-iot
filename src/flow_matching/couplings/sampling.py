"""Pair sampling from transport plans.

EN: Pair sampling from transport plans. This is the single implementation of the multinomial
sampling used by every coupling, trainer and analysis script. A plan is a non-negative `m x n`
matrix with positive row mass; `sample_columns` draws one column per row from that row's
conditional distribution, and `sample_pairs` picks `count` rows without replacement and one
column for each of them.
CN: 从传输计划中采样配对。全库只在这里实现一次多项采样；耦合、训练器与分析脚本都必须调用这里。
"""

from __future__ import annotations

import numpy as np
from jaxtyping import Float, Int


def _validate_plan(plan: Float[np.ndarray, "m n"]) -> None:
    """EN: reject a plan that cannot be sampled (wrong rank, negative, non-finite, empty row).

    CN: 拒绝无法采样的计划（维数不对、负值、非有限、空行）。
    """
    if plan.ndim != 2:
        raise ValueError(f"plan must be a 2-D matrix, got shape {tuple(plan.shape)}")
    if plan.shape[0] < 1 or plan.shape[1] < 1:
        raise ValueError(f"plan must be non-empty, got shape {tuple(plan.shape)}")
    if not np.isfinite(plan).all():
        raise ValueError("plan contains non-finite entries")
    if (plan < 0).any():
        raise ValueError("plan must be non-negative")
    row_mass = plan.sum(axis=1)
    if (row_mass <= 0).any():
        row = int(np.flatnonzero(row_mass <= 0)[0])
        raise ValueError(f"every plan row needs positive mass, but row {row} sums to {row_mass[row]:.3e}")


def _sample_columns_at(
    plan: Float[np.ndarray, "m n"],
    rows: Int[np.ndarray, "count"],
    rng: np.random.Generator,
) -> Int[np.ndarray, "count"]:
    """EN: one column per requested row, drawn from the row's conditional distribution.

    CN: 对每个给定行，按该行的条件分布抽一列。
    """
    columns = np.empty(rows.shape[0], dtype=np.int64)
    for position, row in enumerate(rows):
        weights = np.asarray(plan[int(row)], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError(f"plan row {int(row)} has no mass to sample from")
        probabilities = weights / total
        columns[position] = int(rng.choice(weights.size, p=probabilities))
    return columns


def sample_columns(
    plan: Float[np.ndarray, "m n"],
    rng: np.random.Generator,
) -> Int[np.ndarray, "m"]:
    """EN: sample one column for every row of the plan.

    Row `i` is paired with column `j` with probability `plan[i, j] / sum_j plan[i, j]`. This is
    the sampler used by MAC-style couplings, which keep every source point and re-pair it.

    CN: 为计划的每一行抽一列。第 `i` 行配到第 `j` 列的概率是 `plan[i,j] / sum_j plan[i,j]`。
    这是 MAC 一类“保留每个源点、只重配对”的耦合所用的采样器。
    """
    _validate_plan(plan)
    rows = np.arange(plan.shape[0], dtype=np.int64)
    return _sample_columns_at(plan, rows, rng)


def sample_rows(
    n: int,
    count: int,
    rng: np.random.Generator,
    *,
    replace: bool = False,
) -> Int[np.ndarray, "count"]:
    """EN: indices in `[0, n)`, without replacement by default; `count == n` is a permutation.

    `replace=True` is the i.i.d. draw that the independent coupling needs. Both modes are here so
    that no coupling calls `rng.choice` or `rng.integers` directly for index sampling.

    CN: 取自 `[0, n)` 的下标；默认不放回，`count == n` 时返回一个置换。`replace=True` 是独立耦合所需的
    有放回独立抽样。两种模式都集中在这里，耦合不直接调用 `rng.choice` / `rng.integers` 取下标。
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if replace:
        return np.asarray(rng.integers(0, n, size=count), dtype=np.int64)
    if count > n:
        raise ValueError(f"cannot draw {count} distinct indices from {n} candidates")
    if count == n:
        return np.asarray(rng.permutation(n), dtype=np.int64)
    return np.asarray(rng.choice(n, size=count, replace=False), dtype=np.int64)


def sample_pairs(
    plan: Float[np.ndarray, "m n"],
    rng: np.random.Generator,
    count: int,
) -> tuple[Int[np.ndarray, "count"], Int[np.ndarray, "count"]]:
    """EN: `count` pairs from a coupling plan: distinct rows, one conditional column each.

    Rows are drawn without replacement, so a batch never repeats a source point; the target side
    may repeat because that is what the plan's conditional allows. `count == m` uses every row.

    CN: 从耦合计划中取 `count` 对：行不放回，每行按条件分布抽一列。一个批次不会重复源点；目标侧可能重复，
    因为计划的条件分布允许如此。`count == m` 时使用全部行。
    """
    _validate_plan(plan)
    rows = sample_rows(plan.shape[0], count, rng)
    columns = _sample_columns_at(plan, rows, rng)
    return rows, columns
