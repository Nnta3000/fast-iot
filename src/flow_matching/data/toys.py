"""Toy target distributions for flow-matching experiments.

EN: Five toy targets ported from the existing studies: `two_moons`, `eight_gaussians`,
`checkerboard4` (from `experiments/studies/flow_matching_headroom/level0_gate.py`), a
`gaussian_mixture` whose mode count is `spec.modes`, and a `swiss_roll` projected into
`spec.dim` dimensions by a fixed column-orthonormal matrix. `sample` is deterministic: it forks
the caller's generator by `(spec.seed, split)`, so the same starting generator state and split
always reproduce the same points, while the `train` and `eval` splits never share a random stream.

    `spec.noise` is an additive isotropic Gaussian jitter applied after the base target. It is `0`
    by default, which leaves the ported targets exactly as the studies drew them; a positive value
    blurs the target without changing its mode structure.

CN: 五个玩具目标，移植自现有研究：`two_moons`、`eight_gaussians`、`checkerboard4`（来自
    `experiments/studies/flow_matching_headroom/level0_gate.py`）、模态数为 `spec.modes` 的
    `gaussian_mixture`，以及由固定列正交矩阵投影到 `spec.dim` 维的 `swiss_roll`。`sample` 是确定性的：
    它由 `(spec.seed, split)` 从调用方的生成器分叉，因此相同的起始生成器状态和 split 总是复现相同的点，
    而 `train` 与 `eval` 两条随机流互不复用。`spec.noise` 是在基础目标之后叠加的各向同性高斯抖动；
    默认 `0`，与研究的原始抽样完全一致。
"""

from __future__ import annotations

import zlib

import numpy as np
from jaxtyping import Float

from ..contracts import DatasetKind, DatasetSpec, Split

__all__ = ["TOY_KINDS", "ToyDataset", "mode_centres"]

TOY_KINDS: tuple[DatasetKind, ...] = (
    "two_moons",
    "eight_gaussians",
    "checkerboard4",
    "gaussian_mixture",
    "swiss_roll",
)

_TWO_DIMENSIONAL_KINDS: tuple[DatasetKind, ...] = (
    "two_moons",
    "eight_gaussians",
    "checkerboard4",
)
_SWISS_ROLL_SCALE = 0.2
_TWO_MOONS_SIGMA = 0.05
_MIXTURE_SIGMA = 0.1
_MIXTURE_RADIUS = 2.0
_SPLIT_STREAMS: dict[str, int] = {"train": 0, "eval": 1}

# The eight black cells of the 4x4 board in [-2, 2]^2, as (column, row) offsets from (-2, -2).
_CHECKERBOARD_CELLS: Float[np.ndarray, "cells 2"] = np.asarray(
    [(i, j) for i in range(4) for j in range(4) if (i + j) % 2 == 0],
    dtype=np.float64,
)


def _stable_seed(*parts: object) -> list[int]:
    """Stable NumPy entropy from mixed string/int parts, independent of hash randomisation.

    EN: Matches `experiments/studies/flow_matching/seeds.py`, so the ported mode centres are
    bit-identical to the study's `mixture_d8` / `mixture_d32` bases.
    CN: 与 `experiments/studies/flow_matching/seeds.py` 一致，因此移植后的模态中心与研究的
    `mixture_d8` / `mixture_d32` 基逐位相同。
    """
    return [int(zlib.crc32(str(part).encode("utf-8")) & 0x7FFFFFFF) for part in parts]


def _split_rng(
    spec: DatasetSpec,
    split: Split,
    rng: np.random.Generator,
) -> np.random.Generator:
    """Fork the caller's generator into the stream selected by `split`.

    EN: One fresh draw from `rng` seeds a child generator together with `spec.seed` and the split
    index. A caller who restarts from the same generator state therefore gets the same points; the
    two splits are independent streams rather than the same draw relabelled.
    CN: 从 `rng` 取一次新熵，与 `spec.seed` 和 split 序号共同播种子生成器。调用方从相同状态重启
    即可复现；两个 split 是独立随机流，而不是同一批点换个名字。
    """
    stream_id = _SPLIT_STREAMS.get(split)
    if stream_id is None:
        raise ValueError(f"split must be one of {tuple(_SPLIT_STREAMS)}, got {split!r}")
    draw = [int(value) for value in rng.integers(0, 2**31 - 1, size=3)]
    return np.random.default_rng([int(spec.seed), *draw, stream_id])


def mode_centres(
    dim: int,
    *,
    modes: int = 8,
    seed: int = 0,
) -> Float[np.ndarray, "modes dim"]:
    """The centres of an equal-weight isotropic Gaussian mixture.

    EN: In two dimensions the centres are `modes` equidistant points on the circle of radius 2
    (the study's `eight_gaussians` for `modes=8`). In higher dimensions they are the first `modes`
    columns of a seeded QR basis scaled to radius 2, so the modes are orthogonal and the instance
    is reproducible. When `modes > dim` an orthonormal set is impossible; the centres then become
    deterministic seeded unit directions, which still honours `spec.modes`.

    CN: 二维时中心是半径 2 圆周上的 `modes` 个等距点（`modes=8` 即研究的 `eight_gaussians`）。
    更高维时中心是带种子 QR 基的前 `modes` 列缩放到半径 2，因此模态两两正交且实例可复现。
    当 `modes > dim` 时无法正交，中心改为确定性的带种子单位方向，仍然尊重 `spec.modes`。
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if modes < 1:
        raise ValueError(f"modes must be >= 1, got {modes}")
    if dim == 2:
        angles = np.arange(modes, dtype=np.float64) * (2.0 * np.pi / float(modes))
        centres = np.stack([_MIXTURE_RADIUS * np.cos(angles), _MIXTURE_RADIUS * np.sin(angles)], axis=1)
        return np.ascontiguousarray(centres, dtype=np.float64)
    basis_rng = np.random.default_rng(_stable_seed("mixture-basis", dim, modes, seed))
    if modes <= dim:
        directions, _ = np.linalg.qr(basis_rng.normal(size=(dim, modes)))
        unit = directions.T
    else:
        raw = basis_rng.normal(size=(modes, dim))
        unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    return np.ascontiguousarray(_MIXTURE_RADIUS * unit, dtype=np.float64)


def _two_moons(n: int, rng: np.random.Generator) -> Float[np.ndarray, "n 2"]:
    """The standard two-moons target with Gaussian noise.

    EN: Half the points lie on the upper unit semicircle, the rest on the mirrored lower
    semicircle. For even `n` the draw order is identical to the study's `two_moons`.
    CN: 一半点位于上半单位半圆，其余位于镜像的下半半圆；`n` 为偶数时抽样顺序与研究的
    `two_moons` 完全一致。
    """
    half = (n + 1) // 2
    theta = rng.uniform(0.0, np.pi, size=half)
    outer = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    inner = np.stack([1.0 - np.cos(theta), 0.5 - np.sin(theta)], axis=1)
    points = np.concatenate([outer, inner], axis=0)[:n]
    points = points + _TWO_MOONS_SIGMA * rng.normal(size=points.shape)
    return np.ascontiguousarray(points, dtype=np.float64)


def _gaussian_mixture(
    n: int,
    rng: np.random.Generator,
    centres: Float[np.ndarray, "modes dim"],
) -> Float[np.ndarray, "n dim"]:
    """Equal-weight Gaussian mixture around `centres`, with isotropic sigma 0.1.

    EN: Each point first draws a uniform mode label, then a Gaussian offset in the ambient space.
    CN: 每个点先均匀抽取模态标签，再在环境空间中抽取高斯偏移。
    """
    labels = rng.integers(0, len(centres), size=n)
    points = centres[labels] + _MIXTURE_SIGMA * rng.normal(size=(n, centres.shape[1]))
    return np.ascontiguousarray(points, dtype=np.float64)


def _checkerboard4(n: int, rng: np.random.Generator) -> Float[np.ndarray, "n 2"]:
    """Uniform on the eight black unit squares of the 4x4 board in [-2, 2]^2.

    EN: A cell index is drawn uniformly, then one uniform point inside it. This is the study's
    checkerboard, unchanged.
    CN: 先均匀抽取格子，再在格内均匀取点；与研究的棋盘完全一致。
    """
    chosen = _CHECKERBOARD_CELLS[rng.integers(0, len(_CHECKERBOARD_CELLS), size=n)]
    points = -2.0 + chosen + rng.random((n, 2))
    return np.ascontiguousarray(points, dtype=np.float64)


def _swiss_roll(n: int, rng: np.random.Generator) -> Float[np.ndarray, "n 2"]:
    """Standard 2-D Swiss roll, scaled to a coordinate range comparable with the other toys.

    EN: `t = 1.5*pi*(1 + 2u)`, `(x, y) = t*(cos t, sin t)`. The 0.2 scale is an affine change of
    coordinates; it keeps the target in roughly `[-3, 3]` without changing its manifold.
    CN: `t = 1.5*pi*(1 + 2u)`，`(x,y)=t*(cos t, sin t)`。0.2 的缩放是仿射坐标变换；它把目标限制在
    约 `[-3,3]`，不改变流形。
    """
    u = rng.uniform(0.0, 1.0, size=n)
    t = 1.5 * np.pi * (1.0 + 2.0 * u)
    points = np.stack([t * np.cos(t), t * np.sin(t)], axis=1)
    return np.ascontiguousarray(_SWISS_ROLL_SCALE * points, dtype=np.float64)


def _swiss_roll_projection(dim: int, seed: int) -> Float[np.ndarray, "dim 2"]:
    """Fixed column-orthonormal `dim x 2` projection for the Swiss roll.

    EN: `dim=2` is the identity; higher dimensions use the first two columns of a seeded QR
    basis. The projection preserves pairwise distances, so the intrinsic geometry is unchanged.
    CN: `dim=2` 使用单位矩阵；更高维使用带种子 QR 基的前两列。投影保持两两距离，因此内蕴几何不变。
    """
    if dim < 2:
        raise ValueError(f"swiss_roll needs dim >= 2, got {dim}")
    if dim == 2:
        return np.eye(2, dtype=np.float64)
    rng = np.random.default_rng(_stable_seed("swiss-roll-projection", dim, seed))
    basis, _ = np.linalg.qr(rng.normal(size=(dim, 2)))
    return np.ascontiguousarray(basis[:, :2], dtype=np.float64)


class ToyDataset:
    """A deterministic toy target selected by `spec.kind`.

    EN: Satisfies `contracts.Dataset`; the two-dimensional families require `dim == 2`,
    `gaussian_mixture` uses `spec.modes` with `spec.dim` dimensions, and `swiss_roll` uses a fixed
    projection into `spec.dim >= 2`. `spec.noise` is additive isotropic jitter (see the module
    docstring). Instances are cheap and keep their mode centres and projection so repeated draws
    do not rebuild the seeded basis.

    CN: 满足 `contracts.Dataset`；二维族要求 `dim == 2`，`gaussian_mixture` 使用 `spec.modes`
    与 `spec.dim` 维，`swiss_roll` 使用固定投影到 `spec.dim >= 2`。`spec.noise` 是额外叠加的
    各向同性抖动（见模块文档）。实例很轻，并缓存模态中心与投影，重复抽样不会重建带种子的基。
    """

    spec: DatasetSpec

    def __init__(self, spec: DatasetSpec) -> None:
        """Validate the spec and cache the mode centres when the family needs them.

        EN: Fail early: an unsupported kind, a negative seed, or a two-dimensional family with a
        different `dim` is a configuration error, not a sampling-time surprise.
        CN: 尽早失败：不支持的 kind、负种子、或二维族搭配其它 `dim`，都是配置错误，而不是等到
        抽样时才暴露。
        """
        if spec.seed < 0:
            raise ValueError(f"seed must be >= 0, got {spec.seed}")
        if spec.kind not in TOY_KINDS:
            raise ValueError(
                f"ToyDataset does not support kind {spec.kind!r}; "
                f"known toy kinds: {', '.join(TOY_KINDS)}"
            )
        if spec.kind in _TWO_DIMENSIONAL_KINDS and spec.dim != 2:
            raise ValueError(f"{spec.kind} is two-dimensional; got dim={spec.dim}")
        if spec.kind == "swiss_roll" and spec.dim < 2:
            raise ValueError(f"swiss_roll needs dim >= 2, got dim={spec.dim}")
        self.spec = spec
        self._centres: Float[np.ndarray, "modes dim"] | None = None
        self._projection: Float[np.ndarray, "dim 2"] | None = None
        if spec.kind == "eight_gaussians":
            self._centres = mode_centres(2, modes=8)
        elif spec.kind == "gaussian_mixture":
            self._centres = mode_centres(spec.dim, modes=spec.modes)
        elif spec.kind == "swiss_roll":
            self._projection = _swiss_roll_projection(spec.dim, spec.seed)

    def sample(
        self,
        n: int,
        *,
        split: Split,
        rng: np.random.Generator,
    ) -> Float[np.ndarray, "n d"]:
        """Draw `n` float64 points from the target on the requested split's stream.

        EN: `split` only selects a random stream; it does not change the target distribution.
        The returned array is C-contiguous, finite for the shipped parameters and has shape
        `(n, spec.dim)`.

        CN: `split` 只选择随机流，不改变目标分布。返回值是 C 连续数组，形状 `(n, spec.dim)`，
        内置参数下所有值有限。
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        stream = _split_rng(self.spec, split, rng)
        kind = self.spec.kind
        if kind == "two_moons":
            points = _two_moons(n, stream)
        elif kind == "checkerboard4":
            points = _checkerboard4(n, stream)
        elif kind == "swiss_roll":
            projection = self._projection
            if projection is None:
                raise RuntimeError("internal error: no Swiss roll projection")
            points = _swiss_roll(n, stream) @ projection.T
        else:
            centres = self._centres
            if centres is None:
                raise RuntimeError(f"internal error: no mode centres for kind {kind!r}")
            points = _gaussian_mixture(n, stream, centres)
        if self.spec.noise > 0.0:
            points = points + self.spec.noise * stream.normal(size=points.shape)
        return np.ascontiguousarray(points, dtype=np.float64)
