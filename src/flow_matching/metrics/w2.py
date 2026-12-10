"""Wasserstein-style sample distances used by the flow-matching studies.

CN: 三种样本距离：切片 2-Wasserstein、能量距离和精确 2-Wasserstein（POT）。三者都只接收数组，
不接触模型；精确版本对样本数有显式上限，因为它的代价矩阵是稠密的 `n x m`。
EN: Three sample distances: sliced 2-Wasserstein, energy distance and exact 2-Wasserstein (POT).
All three receive arrays and never touch a model. The exact variant has an explicit sample-count
cap because its cost matrix is dense `n x m`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from jaxtyping import Float

from ._common import as_sample_pair

__all__ = [
    "EXACT_W2_MAX_POINTS",
    "EnergyDistance",
    "ExactW2",
    "SlicedW2",
]

# EN: The cap is a hard guard, not a tuning knob: 1024 x 1024 float64 costs 8 MB and POT's network
# simplex is the slow part; larger samples belong to sliced/energy metrics.
# CN: 该上限是硬性保护而非调参项：1024 x 1024 的 float64 代价矩阵为 8 MB，POT 的网络单纯形才是瓶颈；
# 更大的样本应使用切片或能量距离。
EXACT_W2_MAX_POINTS: int = 1024


@dataclass
class SlicedW2:
    """Sliced 2-Wasserstein distance with random one-dimensional projections.

    EN: Draw `projections` standard-normal directions from `seed`, project both samples, sort each
    projected coordinate and average the per-direction 1-D 2-Wasserstein distances. This is the
    convention of `experiments/studies/flow_matching/run.py::_sliced_w2`: the average is taken over
    per-direction distances (not their root-mean-square). When the two sample counts differ, both
    quantile functions are evaluated on `max(n, m)` equally spaced levels; for equal counts this is
    exactly the sorted-coordinate formula of the study.
    CN: 按 `seed` 抽取 `projections` 个标准正态方向，投影、排序并对每个方向的 1 维 2-Wasserstein 距离取均值。
    这与源研究 `_sliced_w2` 的约定一致（对每个方向的距离取均值，而非均方根）。样本数不同时，两条分位函数
    在 `max(n, m)` 个等距分位点上求值；样本数相同时与研究的排序公式完全相同。
    """

    projections: int
    seed: int = 0
    name: str = field(init=False, default="sliced_w2")

    def __post_init__(self) -> None:
        if self.projections < 1:
            raise ValueError(f"projections must be >= 1, got {self.projections}")

    def __call__(
        self,
        generated: Float[np.ndarray, "n d"],
        reference: Float[np.ndarray, "m d"],
    ) -> float:
        """Return the mean per-direction 1-D 2-Wasserstein distance.

        CN: 返回每个随机方向上一维 2-Wasserstein 距离的均值。

        Args:
            generated: generated samples, shape `(n, d)`.
            reference: reference samples, shape `(m, d)`.

        Returns:
            A non-negative distance; zero for identical samples.
        """
        first, second = as_sample_pair(generated, reference, metric=self.name)

        # EN: Directions are redrawn from the stored seed on every call, so the value is a pure
        # function of the two inputs (the dimension is only known at call time).
        # CN: 每次调用都从保存的 seed 重新抽取方向，因此结果是两个输入的纯函数（维度只在调用时已知）。
        rng = np.random.default_rng(self.seed)
        directions = rng.normal(size=(self.projections, first.shape[1]))
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions = directions / np.maximum(norms, np.finfo(np.float64).tiny)

        common = max(first.shape[0], second.shape[0])
        first_projected = _quantile_columns(first @ directions.T, common=common)
        second_projected = _quantile_columns(second @ directions.T, common=common)
        per_direction = np.sqrt(np.mean(np.square(first_projected - second_projected), axis=0))
        return float(per_direction.mean())


def _quantile_columns(
    values: Float[np.ndarray, "n projections"],
    *,
    common: int,
) -> Float[np.ndarray, "common projections"]:
    """Sort projected coordinates, or evaluate their quantile function on a common grid.

    CN: 对投影坐标排序；样本数不同时在公共分位点网格上求分位函数。

    Args:
        values: projected samples, shape `(n, projections)`.
        common: number of quantile levels to evaluate.

    Returns:
        Shape `(common, projections)`; for `n == common` this is the sorted input.
    """
    ordered = np.sort(values, axis=0)
    if ordered.shape[0] == common:
        return ordered
    levels = np.linspace(0.0, 1.0, common)
    return np.quantile(ordered, levels, axis=0)


@dataclass
class EnergyDistance:
    """Energy distance between two samples.

    EN: `2 E||X - Y|| - E||X - X'|| - E||Y - Y'||`, the V-statistic convention of the source study
    (the self-terms include the zero diagonal). Pairwise distances are computed blockwise with the
    Gram identity, so memory is `O(block * max(n, m))` rather than `O(n * m * d)`. The finite-sample
    statistic can be slightly negative for samples from the same distribution, so the result is
    clamped at zero.
    CN: `2 E||X - Y|| - E||X - X'|| - E||Y - Y'||`，沿用源研究的 V-统计量约定（自项包含零对角线）。
    成对距离按块用 Gram 恒等式计算，内存为 `O(block * max(n, m))` 而非 `O(n * m * d)`。
    同分布样本的有限样本统计量可能略为负，故结果截断为零。
    """

    block: int = 512
    name: str = field(init=False, default="energy")

    def __post_init__(self) -> None:
        if self.block < 1:
            raise ValueError(f"block must be >= 1, got {self.block}")

    def __call__(
        self,
        generated: Float[np.ndarray, "n d"],
        reference: Float[np.ndarray, "m d"],
    ) -> float:
        """Return the non-negative energy distance.

        CN: 返回非负的能量距离。

        Args:
            generated: generated samples, shape `(n, d)`.
            reference: reference samples, shape `(m, d)`.

        Returns:
            Energy distance; zero for identical samples.
        """
        first, second = as_sample_pair(generated, reference, metric=self.name)
        cross = _mean_pairwise_distance(first, second, block=self.block)
        self_first = _mean_pairwise_distance(first, first, block=self.block)
        self_second = _mean_pairwise_distance(second, second, block=self.block)
        value = 2.0 * cross - self_first - self_second
        return float(max(value, 0.0))


def _mean_pairwise_distance(
    first: Float[np.ndarray, "n d"],
    second: Float[np.ndarray, "m d"],
    *,
    block: int,
) -> float:
    """Mean Euclidean distance over all `n * m` pairs, computed in row blocks.

    CN: 按行块计算全部 `n * m` 对之间的平均欧氏距离。

    Args:
        first: rows of the pair matrix, shape `(n, d)`.
        second: columns of the pair matrix, shape `(m, d)`.
        block: number of rows held in memory at once.

    Returns:
        The mean Euclidean distance.
    """
    second_squared = np.einsum("mi,mi->m", second, second)
    total = 0.0
    for start in range(0, first.shape[0], block):
        chunk = first[start : start + block]
        chunk_squared = np.einsum("ni,ni->n", chunk, chunk)
        squared = chunk_squared[:, None] + second_squared[None, :] - 2.0 * (chunk @ second.T)
        distances = np.sqrt(np.maximum(squared, 0.0))
        total += float(distances.sum())
    return total / float(first.shape[0] * second.shape[0])


@dataclass
class ExactW2:
    """Exact 2-Wasserstein distance from POT on small samples.

    EN: Uniform masses, squared Euclidean cost and `ot.emd2`; returns the square root, i.e. the
    2-Wasserstein distance in the same units as the points. The class refuses more than
    `EXACT_W2_MAX_POINTS = 1024` points per sample both at construction (`max_points`) and at call
    time (the actual array lengths), so a large sample cannot silently build a huge dense matrix.
    CN: 均匀质量、平方欧氏代价、`ot.emd2`，返回平方根（即与点同量纲的 2-Wasserstein 距离）。构造时
    （`max_points`）和调用时（实际数组长度）都拒绝超过 `EXACT_W2_MAX_POINTS = 1024` 的样本，
    避免大样本静默构造巨型稠密矩阵。
    """

    max_points: int = EXACT_W2_MAX_POINTS
    num_iter_max: int = 5_000_000
    name: str = field(init=False, default="exact_w2")

    def __post_init__(self) -> None:
        if not 1 <= self.max_points <= EXACT_W2_MAX_POINTS:
            raise ValueError(
                f"ExactW2 is capped at {EXACT_W2_MAX_POINTS} points per sample, "
                f"got max_points={self.max_points}"
            )
        if self.num_iter_max < 1:
            raise ValueError(f"num_iter_max must be >= 1, got {self.num_iter_max}")

    def __call__(
        self,
        generated: Float[np.ndarray, "n d"],
        reference: Float[np.ndarray, "m d"],
    ) -> float:
        """Return the exact 2-Wasserstein distance.

        CN: 返回精确 2-Wasserstein 距离。

        Args:
            generated: generated samples, shape `(n, d)`.
            reference: reference samples, shape `(m, d)`.

        Returns:
            The 2-Wasserstein distance under uniform masses.

        Raises:
            ValueError: if either sample exceeds `max_points`.
            ImportError: if POT is not installed.
        """
        first, second = as_sample_pair(generated, reference, metric=self.name)
        if first.shape[0] > self.max_points or second.shape[0] > self.max_points:
            raise ValueError(
                f"ExactW2 solves a dense OT problem and is capped at {self.max_points} points "
                f"per sample; got {first.shape[0]} generated and {second.shape[0]} reference. "
                "Subsample before calling, or use SlicedW2/EnergyDistance."
            )
        try:
            import ot
        except ImportError as exc:  # pragma: no cover - POT is a declared dependency
            raise ImportError(
                "ExactW2 requires the POT package; install it with `pip install POT`."
            ) from exc

        first_squared = np.einsum("ni,ni->n", first, first)
        second_squared = np.einsum("mi,mi->m", second, second)
        cost = first_squared[:, None] + second_squared[None, :] - 2.0 * (first @ second.T)
        np.maximum(cost, 0.0, out=cost)

        weights_first = np.full(first.shape[0], 1.0 / first.shape[0], dtype=np.float64)
        weights_second = np.full(second.shape[0], 1.0 / second.shape[0], dtype=np.float64)
        result = ot.emd2(
            weights_first,
            weights_second,
            cost,
            numItermax=self.num_iter_max,
        )
        if isinstance(result, list):
            # EN: POT returns one cost per target for multi-target calls; this call has one target.
            # CN: POT 在多目标调用时按目标返回代价列表；此处只有一个目标。
            raise RuntimeError("POT returned a list of costs for a single transport problem")
        value = float(result)
        if not np.isfinite(value):
            raise RuntimeError(f"POT returned a non-finite transport cost: {value!r}")
        return float(np.sqrt(max(value, 0.0)))
