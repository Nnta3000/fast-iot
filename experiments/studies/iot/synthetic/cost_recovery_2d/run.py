"""
EN: **2-D exact-vs-Sinkhorn cost recovery (Item 1).** Family A Mahalanobis, Family B distance powers; observed plans
    exact or Sinkhorn at the true epsilon; estimators E1 exact regret and E2 entropic regret. No training.

CN: **二维 exact vs Sinkhorn 代价恢复（Item 1）。** Family A Mahalanobis，Family B 距离幂；观测计划为 exact 或
    真实 epsilon 的 Sinkhorn；估计器 E1 exact regret 与 E2 entropic regret。不训练。

    python -m experiments.studies.iot.synthetic.cost_recovery_2d.run --instances 20
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import ot
from scipy.optimize import minimize

OUT = Path("experiments/out/cost_recovery_2d")
N = 100
EPS = (0.01, 0.1, 1.0, 10.0)
PS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
INSTANCES = 20
RECOVERED_COST = 0.05
RECOVERED_PLAN = 0.05


def _cost_a(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """EN: (x-y)^T W (x-y), W symmetric trace 1. CN: Mahalanobis 代价。"""
    d = x[:, None, :] - y[None, :, :]
    return (w[0] * d[..., 0] ** 2 + 2.0 * w[1] * d[..., 0] * d[..., 1] + w[2] * d[..., 1] ** 2)


def _cost_b(x: np.ndarray, y: np.ndarray, p: float, norm: float) -> np.ndarray:
    """EN: unit-Frobenius ||x-y||^p. CN: 单位 Frobenius 的距离幂。"""
    d = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
    return (d ** p) / norm


def _features_a(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """EN: three Mahalanobis feature columns. CN: 三个 Mahalanobis 特征列。"""
    d = x[:, None, :] - y[None, :, :]
    return np.stack([d[..., 0] ** 2, d[..., 0] * d[..., 1], d[..., 1] ** 2], axis=2)


def _features_b(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, tuple[float, ...]]:
    """EN: six unit-norm distance-power features. CN: 六个单位范数距离幂特征。"""
    d = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=-1)
    columns = []
    for p in PS:
        column = d ** p
        columns.append(column / np.linalg.norm(column))
    return np.stack(columns, axis=2), tuple(float(np.linalg.norm(d ** p)) for p in PS)


def _sinkhorn(a: np.ndarray, b: np.ndarray, cost: np.ndarray, eps: float) -> np.ndarray:
    """EN: log-domain Sinkhorn plan. CN: 对数域 Sinkhorn 计划。"""
    plan = ot.sinkhorn(a, b, cost, reg=float(eps), method="sinkhorn_log",
                       numItermax=100_000, stopThr=1e-9)
    plan = np.clip(plan, 0.0, None)
    return np.asarray(plan, dtype=np.float64)


def _ot_eps(a: np.ndarray, b: np.ndarray, cost: np.ndarray, eps: float) -> tuple[float, np.ndarray]:
    """EN: <c,pi> + eps KL(pi||a b). CN: 熵正则 OT 值。"""
    plan = _sinkhorn(a, b, cost, eps)
    product = a[:, None] * b[None, :]
    kl = float(np.sum(plan * np.log(np.clip(plan, 1e-300, None) / product)))
    return float(np.sum(cost * plan) + eps * kl), plan


def _exact_plan(a: np.ndarray, b: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """EN: exact EMD plan. CN: 精确 EMD 计划。"""
    return np.asarray(ot.emd(a, b, cost, numItermax=2_000_000), dtype=np.float64)


def _exact_value(a: np.ndarray, b: np.ndarray, cost: np.ndarray) -> float:
    """EN: exact OT value. CN: 精确 OT 值。"""
    return float(ot.emd2(a, b, cost, numItermax=2_000_000))


def _centered(cost: np.ndarray) -> np.ndarray:
    """EN: remove row/column constants. CN: 去掉行/列常数。"""
    return cost - cost.mean(0, keepdims=True) - cost.mean(1, keepdims=True) + cost.mean()


def _cost_error(estimated: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """EN: raw and optimally rescaled double-centred cost error. CN: 原始与最优缩放后的双中心代价误差。"""
    e = _centered(estimated)
    t = _centered(truth)
    denominator = float(np.linalg.norm(t))
    raw = float(np.linalg.norm(e - t) / denominator)
    alpha = float(np.sum(e * t) / max(np.sum(e * e), 1e-30))
    scaled = float(np.linalg.norm(alpha * e - t) / denominator)
    return raw, scaled


def _plan_errors(a: np.ndarray, b: np.ndarray, estimated: np.ndarray, truth: np.ndarray,
                 *, eps: float | None) -> tuple[float, float]:
    """EN: fresh-marginal plan distance and excess true cost. CN: 新 marginal 计划距离与真实代价超出。"""
    if eps is None:
        p_hat = _exact_plan(a, b, estimated)
        p_true = _exact_plan(a, b, truth)
        true_value = float(np.sum(truth * p_true))
    else:
        p_hat = _sinkhorn(a, b, estimated, eps)
        p_true = _sinkhorn(a, b, truth, eps)
        true_value = float(np.sum(truth * p_true))
    plan_rel = float(np.linalg.norm(p_hat - p_true) / max(np.linalg.norm(p_true), 1e-30))
    excess = float((np.sum(truth * p_hat) - true_value) / max(abs(true_value), 1e-30))
    return plan_rel, excess


def _observation_error(a: np.ndarray, b: np.ndarray, observed: np.ndarray, estimated: np.ndarray,
                       *, eps: float | None) -> float:
    """EN: plan error at the observation marginals/solver. CN: 观测 marginal/求解器下的计划误差。"""
    if eps is None:
        recovered = _exact_plan(a, b, estimated)
    else:
        recovered = _sinkhorn(a, b, estimated, eps)
    return float(np.linalg.norm(recovered - observed) / max(np.linalg.norm(observed), 1e-30))


def _softmax(logits: np.ndarray) -> np.ndarray:
    """EN: softmax with a fixed final zero logit. CN: 末位固定为零的 softmax。"""
    values = np.concatenate([logits, np.zeros(1)])
    values = values - values.max()
    exp = np.exp(values)
    return exp / exp.sum()


def _fit_a(features: np.ndarray, observed: np.ndarray, a: np.ndarray, b: np.ndarray, truth: np.ndarray,
           *, eps: float | None, starts: int = 2) -> tuple[np.ndarray, dict[str, float]]:
    """EN: fit Family A W by E1/E2. CN: 用 E1/E2 拟合 Family A 的 W。"""
    def weights(z: np.ndarray) -> np.ndarray:
        lower = np.array([[z[0], 0.0], [z[1], z[2]]])
        matrix = lower @ lower.T
        trace = float(np.trace(matrix))
        if trace <= 1e-12:
            return np.eye(2) * 0.5
        matrix = matrix / trace
        return np.array([matrix[0, 0], matrix[0, 1], matrix[1, 1]])

    def objective(z: np.ndarray) -> float:
        w = weights(z)
        cost = features @ w
        if eps is None:
            return float(np.sum(cost * observed) - _exact_value(a, b, cost))
        value, _ = _ot_eps(a, b, cost, eps)
        return float(np.sum(cost * observed) - value)

    rng = np.random.default_rng(0)
    initial = [np.array([1.0, 0.0, 1.0]), rng.normal(size=3)]
    best = None
    for start in initial[:starts]:
        result = minimize(objective, start, method="L-BFGS-B", bounds=[(-3, 3)] * 3,
                          options={"maxiter": 120, "ftol": 1e-9})
        if best is None or result.fun < best.fun:
            best = result
    assert best is not None
    w = weights(best.x)
    cost = features @ w
    raw, scaled = _cost_error(cost, truth)
    plan_rel, excess = _plan_errors(a, b, cost, truth, eps=None)
    return w, {"objective": float(best.fun), "cost_rel": raw, "cost_rel_scaled": scaled,
               "plan_rel_fresh": plan_rel, "plan_cost_rel_fresh": excess}


def _fit_b(features: np.ndarray, observed: np.ndarray, a: np.ndarray, b: np.ndarray, truth_member: int,
           *, eps: float | None, starts: int = 2) -> tuple[np.ndarray, dict[str, float]]:
    """EN: fit Family B simplex by E1/E2. CN: 用 E1/E2 拟合 Family B 单纯形。"""
    def objective(theta: np.ndarray) -> float:
        cost = features @ theta
        if eps is None:
            return float(np.sum(cost * observed) - _exact_value(a, b, cost))
        value, _ = _ot_eps(a, b, cost, eps)
        return float(np.sum(cost * observed) - value)

    starts_theta = [np.full(len(PS), 1.0 / len(PS))]
    for index in range(len(PS)):
        vertex = np.zeros(len(PS))
        vertex[index] = 1.0
        starts_theta.append(vertex)
    best = None
    for start in starts_theta:
        result = minimize(objective, start, method="SLSQP", bounds=[(0.0, 1.0)] * len(PS),
                          constraints={"type": "eq", "fun": lambda t: float(t.sum() - 1.0)},
                          options={"maxiter": 150, "ftol": 1e-9})
        if best is None or result.fun < best.fun:
            best = result
    assert best is not None
    theta = np.clip(best.x, 0.0, None)
    theta = theta / theta.sum()
    cost = features @ theta
    truth = features[..., truth_member]
    raw, scaled = _cost_error(cost, truth)
    plan_rel, excess = _plan_errors(a, b, cost, truth, eps=None)
    selected = int(np.argmax(theta))
    return theta, {"objective": float(best.fun), "cost_rel": raw, "cost_rel_scaled": scaled,
                   "plan_rel_fresh": plan_rel, "plan_cost_rel_fresh": excess,
                   "selected_member": float(selected), "selected_true": float(selected == truth_member)}


def _instance(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                                  np.ndarray, np.ndarray]:
    """EN: one points/marginals draw plus fresh marginals. CN: 一组点/边际与新的边际。"""
    x = rng.normal(size=(N, 2))
    y = rng.normal(size=(N, 2))
    a = rng.dirichlet(np.ones(N))
    b = rng.dirichlet(np.ones(N))
    a2 = rng.dirichlet(np.ones(N))
    b2 = rng.dirichlet(np.ones(N))
    return x, y, a, b, a2, b2


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="2-D exact vs Sinkhorn cost recovery")
    parser.add_argument("--instances", type=int, default=INSTANCES)
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(20261204)
    started = time.perf_counter()
    for instance in range(int(args.instances)):
        x, y, a, b, a2, b2 = _instance(rng)
        features_a = _features_a(x, y)
        features_b, norms = _features_b(x, y)
        # Family A truth: random PSD trace 1.
        angle = rng.uniform(0.0, np.pi)
        ratio = rng.uniform(0.2, 5.0)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        matrix = rotation @ np.diag([1.0, ratio]) @ rotation.T
        matrix = matrix / np.trace(matrix)
        truth_a = np.array([matrix[0, 0], matrix[0, 1], matrix[1, 1]])
        cost_a = features_a @ truth_a
        # Family B truths.
        truths_b = []
        for p_index, p in enumerate(PS):
            truth = np.zeros(len(PS))
            truth[p_index] = 1.0
            cost = features_b @ truth
            truths_b.append((p, truth, cost))
        observations: list[tuple[str, float | None]] = [("exact", None)] + [("sinkhorn", eps) for eps in EPS]
        for obs_name, eps in observations:
            if obs_name == "exact":
                observed_a = _exact_plan(a, b, cost_a)
                observed_b = [(p, _exact_plan(a, b, cost)) for p, truth, cost in truths_b]
            else:
                observed_a = _sinkhorn(a, b, cost_a, float(eps))
                observed_b = [(p, _sinkhorn(a, b, cost, float(eps))) for p, truth, cost in truths_b]
            for estimator in ("E1", "E2"):
                if estimator == "E2" and eps is None:
                    continue
                w, metrics = _fit_a(features_a, observed_a, a, b, cost_a,
                                    eps=None if estimator == "E1" else float(eps))
                rows.append({"family": "A", "p": float("nan"), "instance": instance, "observation": obs_name,
                             "eps": -1.0 if eps is None else float(eps), "estimator": estimator,
                             "plan_rel_obs": _observation_error(a, b, observed_a, features_a @ w,
                                                                eps=None if eps is None else float(eps)),
                             **metrics})
                for p, truth, cost in truths_b:
                    observed = observed_b[PS.index(p)][1]
                    theta, metrics_b = _fit_b(features_b, observed, a, b, PS.index(p),
                                              eps=None if estimator == "E1" else float(eps))
                    rows.append({"family": "B", "p": float(p), "instance": instance, "observation": obs_name,
                                 "eps": -1.0 if eps is None else float(eps), "estimator": estimator,
                                 "plan_rel_obs": _observation_error(a, b, observed, features_b @ theta,
                                                                    eps=None if eps is None else float(eps)),
                                 **metrics_b})
        if instance % 2 == 0:
            print(f"instance {instance + 1}/{args.instances}  {time.perf_counter() - started:.1f}s", flush=True)
    csv_path = OUT / "recovery_2d.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "recovery_2d.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} ({len(rows)} rows) in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
