"""
EN: **Structural metrics for the amended Level 0 study.** In-support fraction, mode coverage, exact W2 (2,048),
    sliced W2 (4,096, secondary) and their real-sample references/floors.

    The 25-Gaussian support is distance <= 4 sigma (0.2) to a centre. The checkerboard support is the union of the
    eight black unit squares in [-2,2]^2. The pinwheel support is distance <= 3 sigma_perp (0.15) to one of the five
    arm segments from the origin to radius 2.5.

CN: **修订版 Level 0 的结构指标。** in-support 比例、mode coverage、精确 W2（2048）、切片 W2（4096，次要）
    及其真实样本参考/floor。25 高斯支持为到中心 <= 4 sigma；棋盘支持为八个黑格；风车支持为到五条
    从原点到半径 2.5 的臂线段距离 <= 3 sigma_perp。

    python -m experiments.studies.flow_matching.headroom.level0_metrics
"""

from __future__ import annotations

import math

import numpy as np
import ot
import torch

from experiments.studies.flow_matching.coupling.run import EVAL_POINTS, _rollout, _sliced_w2
from experiments.studies.flow_matching.headroom.level0_gate import target

TARGETS = ("checkerboard4", "gaussians25", "pinwheel5")
WIDTHS = (16, 64)
NFE_GRID = (1, 2, 4, 8, 32)
GENERATED = 4096
EXACT_POINTS = 2048
PRIMARY = {"checkerboard4": "in_support", "gaussians25": "coverage", "pinwheel5": "in_support"}
MODE_COUNT = {"checkerboard4": 8, "gaussians25": 25, "pinwheel5": 5}

_GAUSSIAN_CENTRES = np.asarray([(x, y) for x in np.linspace(-2.0, 2.0, 5)
                                for y in np.linspace(-2.0, 2.0, 5)])
_PINWHEEL_ANGLES = 2.0 * np.pi * np.arange(5) / 5.0
_PINWHEEL_RADIUS = 2.5
_PINWHEEL_SIGMA_PERP = 0.15


def _gaussian_labels(points: np.ndarray) -> np.ndarray:
    """EN: nearest of the 25 centres. CN: 25 个中心的最近者。"""
    distance = ((points[:, None, :] - _GAUSSIAN_CENTRES[None, :, :]) ** 2).sum(-1)
    return np.argmin(distance, axis=1)


def _gaussian_support(points: np.ndarray) -> tuple[float, float, int]:
    """EN: within 0.2 of a centre; coverage = centres with >=1% of all samples. CN: 距离中心 0.2 内；覆盖为至少 1% 样本的中心数。"""
    labels = _gaussian_labels(points)
    nearest = np.sqrt(((points - _GAUSSIAN_CENTRES[labels]) ** 2).sum(-1))
    inside = nearest <= 0.2
    counts = np.bincount(labels[inside], minlength=len(_GAUSSIAN_CENTRES))
    covered = counts >= max(1, 0.01 * len(points))
    return float(inside.mean()), float(covered.mean()), int(covered.sum())


def _checkerboard_support(points: np.ndarray) -> tuple[float, float, int]:
    """EN: inside one of the eight black unit squares; coverage = squares with >=1% of all samples. CN: 八个黑格内；覆盖为至少 1% 样本的黑格数。"""
    inside_board = np.all((points >= -2.0) & (points <= 2.0), axis=1)
    index = np.floor(points + 2.0).astype(np.int64)
    index = np.clip(index, 0, 3)
    black = (index[:, 0] + index[:, 1]) % 2 == 0
    inside = inside_board & black
    cell = index[:, 0] * 4 + index[:, 1]
    counts = np.bincount(cell[inside], minlength=16)
    counts = counts.reshape(4, 4)
    covered = 0
    for i in range(4):
        for j in range(4):
            if (i + j) % 2 == 0:
                covered += int(counts[i, j] >= max(1, 0.01 * len(points)))
    return float(inside.mean()), float(covered / 8.0), int(covered)


def _pinwheel_support(points: np.ndarray) -> tuple[float, float, int]:
    """EN: distance <= 0.15 to a segment from the origin to radius 2.5 at angle 2*pi*k/5; coverage = arms with >=1% of samples. CN: 到五条臂线段距离 <= 0.15；覆盖为至少 1% 样本的臂数。"""
    inside_any = np.zeros(len(points), dtype=bool)
    counts = np.zeros(5, dtype=np.int64)
    for arm, angle in enumerate(_PINWHEEL_ANGLES):
        along = points[:, 0] * math.cos(angle) + points[:, 1] * math.sin(angle)
        across = -points[:, 0] * math.sin(angle) + points[:, 1] * math.cos(angle)
        inside = (along >= 0.0) & (along <= _PINWHEEL_RADIUS) & (np.abs(across) <= _PINWHEEL_SIGMA_PERP)
        inside_any |= inside
        counts[arm] = int(inside.sum())
    covered = counts >= max(1, 0.01 * len(points))
    return float(inside_any.mean()), float(covered.mean()), int(covered.sum())


def support(points: np.ndarray, name: str) -> tuple[float, float, int]:
    """EN: (in-support fraction, coverage fraction, covered mode count). CN: (in-support 比例, 覆盖率, 覆盖模态数)。"""
    if name == "gaussians25":
        return _gaussian_support(points)
    if name == "checkerboard4":
        return _checkerboard_support(points)
    if name == "pinwheel5":
        return _pinwheel_support(points)
    raise ValueError(f"unknown target: {name!r}")


def exact_w2(first: np.ndarray, second: np.ndarray) -> float:
    """EN: exact 2-Wasserstein on the first 2,048 points, uniform masses. CN: 前 2048 点的精确 W2，均匀质量。"""
    a = np.asarray(first[:EXACT_POINTS], dtype=np.float64)
    b = np.asarray(second[:EXACT_POINTS], dtype=np.float64)
    difference = a[:, None, :] - b[None, :, :]
    cost = np.einsum("bcd,bcd->bc", difference, difference)
    mass = np.full(len(a), 1.0 / len(a), dtype=np.float64)
    value = ot.emd2(mass, mass, cost, numItermax=5_000_000)
    return float(math.sqrt(value))


_FLOOR_CACHE: dict[tuple[str, str], float] = {}
_REFERENCE_CACHE: dict[str, tuple[float, float, int]] = {}


def floor(name: str, metric: str) -> float:
    """EN: real-real floor for exact/sliced W2. CN: 真实-真实 floor。"""
    key = (name, metric)
    if key not in _FLOOR_CACHE:
        if metric == "exact_w2":
            _FLOOR_CACHE[key] = exact_w2(target(name, EXACT_POINTS, 40001), target(name, EXACT_POINTS, 40002))
        elif metric == "sliced_w2":
            _FLOOR_CACHE[key] = _sliced_w2(target(name, EVAL_POINTS, 40001), target(name, EVAL_POINTS, 40002),
                                           projections=512, seed=1)
        else:
            raise ValueError(metric)
    return _FLOOR_CACHE[key]


def real_reference(name: str) -> tuple[float, float, int]:
    """EN: in-support/coverage of one fresh real 4,096 sample. CN: 一份新的真实 4096 样本的结构指标。"""
    if name not in _REFERENCE_CACHE:
        _REFERENCE_CACHE[name] = support(target(name, GENERATED, 40001), name)
    return _REFERENCE_CACHE[name]


def evaluate_samples(samples: np.ndarray, fresh: np.ndarray, name: str) -> dict[str, float]:
    """EN: all amended metrics for one generated cloud. CN: 一个生成样本云的全部新指标。"""
    in_support, coverage, covered = support(samples, name)
    return {"in_support": in_support, "coverage": coverage, "covered_modes": float(covered),
            "exact_w2": exact_w2(samples, fresh),
            "sliced_w2": _sliced_w2(samples, fresh, projections=512, seed=1)}


def evaluate_model(model: torch.nn.Module, name: str, seed: int, device: str,
                   nfes: tuple[int, ...] = NFE_GRID) -> list[dict[str, float]]:
    """EN: metrics at the NFE grid with fixed evaluation noise. CN: 固定评估噪声下的 NFE 网格指标。"""
    fresh = target(name, GENERATED, 30001 + int(seed))
    reference = real_reference(name)
    rows: list[dict[str, float]] = []
    for nfe in nfes:
        samples, straightness = _rollout(model, nfe=int(nfe), sampler="euler", device=device,
                                         seed=int(seed) + 1, points=GENERATED)
        metrics = evaluate_samples(samples, fresh, name)
        rows.append({**metrics, "nfe": float(nfe), "straightness": float(straightness),
                     "real_in_support": reference[0], "real_coverage": reference[1],
                     "exact_w2_floor": floor(name, "exact_w2"), "sliced_w2_floor": floor(name, "sliced_w2")})
    return rows


def main() -> int:
    """EN: print the real references and floors. CN: 打印真实参考与 floor。"""
    for name in TARGETS:
        in_support, coverage, covered = real_reference(name)
        print(f"{name}: real in-support {in_support:.4f}, coverage {coverage:.4f} ({covered}/{MODE_COUNT[name]}), "
              f"exact floor {floor(name, 'exact_w2'):.4f}, sliced floor {floor(name, 'sliced_w2'):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
