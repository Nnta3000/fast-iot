"""
EN: **MAC time-integration diagnostic.** The MAC coupling cost is an expectation over `t` of the model's
    prediction error. The paper replaces it with a two-point average at `t=0` and `t=1`. This script asks
    whether that replacement changes the coupling: for a fixed 2-D `mac_full` checkpoint and a fixed pool,
    it computes the `B x B` cost on a trapezoid grid of `K=2,4,8,16` time points, solves the plan with the
    same Sinkhorn settings as `mac_full` and with exact EMD, and compares the plans against the `K=16`
    reference. It trains nothing and never touches the solver path.

    The intermediate-`t` cost is not separable: `x_t=(1-t)x0+t x1` depends on both sides, so each time point
    needs `B^2` forward passes (not two Gram matrices). `B=128` keeps this a toy.

CN: **MAC 时间积分诊断。** MAC 耦合代价是模型预测误差对 `t` 的期望；论文用 `t=0/1` 两点平均代替。本脚本
    在固定的二维 `mac_full` checkpoint 与固定 pool 上，用 `K=2,4,8,16` 的梯形时间网格计算 `B×B` 代价，
    以与 `mac_full` 相同的 Sinkhorn 设置和精确 EMD 求解计划，并与 `K=16` 参考比较。不训练，不改求解器路径。
    中间 `t` 的代价不可分离，每个时间点需要 `B^2` 次前向；`B=128` 使其保持玩具规模。

    python -m experiments.studies.flow_matching_headroom.level0_section4 --run \
        --targets checkerboard4 gaussians25 --widths 16 64 --seeds 0 --arms mac_full
    python -m experiments.studies.flow_matching_headroom.mac_time.run
    python -m experiments.studies.flow_matching_headroom.mac_time.analyse
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiments.harness.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching.run import VelocityMLP
from experiments.studies.flow_matching.seeds import seed_int
from experiments.studies.flow_matching_headroom.cifar import _emd_plan, _gram, _sinkhorn_log
from experiments.studies.flow_matching_headroom.level0_gate import _data_for, _step_batch, _streams_for
from experiments.studies.flow_matching_headroom.level0_section4 import (
    _commit,
    _mac_error_matrix,
    _plan_props,
    _w2_columns,
)

STUDY = "flow_matching_headroom_mac_time"
OUT = Path("experiments/out/flow_matching_headroom/mac_time")
CHECKPOINTS = Path("experiments/out/flow_matching_headroom/level0_section4/runs")
INSTANCES = ("checkerboard4", "gaussians25")
WIDTHS = (16, 64)
SEED = 0
POOL = 128
TIME_POINTS = (2, 4, 8, 16)
SOLVERS = ("sinkhorn", "emd")
REG = 0.1
ITERS = 300
SAMPLES = 5


def _trapezoid(points: int) -> tuple[torch.Tensor, torch.Tensor]:
    """EN: uniform trapezoid nodes and weights on `[0,1]`; `K=2` is the paper's endpoint average.
    CN: `[0,1]` 上均匀梯形节点与权重；`K=2` 即论文的端点平均。"""
    if int(points) < 2:
        raise ValueError("need at least two time points")
    nodes = np.linspace(0.0, 1.0, int(points))
    weights = np.full(int(points), 1.0 / (int(points) - 1))
    weights[0] = weights[-1] = 0.5 / (int(points) - 1)
    return torch.from_numpy(nodes).float(), torch.from_numpy(weights).float()


@torch.no_grad()
def _mac_cost(model: VelocityMLP, x0: torch.Tensor, x1: torch.Tensor, points: int,
              device: str) -> torch.Tensor:
    """EN: `B x B` MAC cost on a trapezoid time grid; the generic path that also works at intermediate `t`.
    CN: 梯形时间网格上的 `B×B` MAC 代价；支持中间 `t` 的通用路径。"""
    nodes, weights = _trapezoid(points)
    nodes = nodes.to(device)
    weights = weights.to(device)
    target = (x1[None, :, :] - x0[:, None, :]).reshape(-1, 2)
    total = torch.zeros((x0.shape[0], x1.shape[0]), dtype=x0.dtype, device=device)
    for node, weight in zip(nodes, weights):
        mixture = ((1.0 - node) * x0[:, None, :] + node * x1[None, :, :]).reshape(-1, 2)
        times = torch.full((mixture.shape[0], 1), float(node), dtype=x0.dtype, device=device)
        velocity = model(mixture, times)
        cost = ((velocity - target) ** 2).sum(1).reshape(x0.shape[0], x1.shape[0])
        total = total + weight * cost
    return total


def _checkpoint(root: Path, name: str, width: int, seed: int) -> Path:
    """EN: the `mac_full` state file for one instance. CN: 单实例的 `mac_full` 状态文件。"""
    return root / f"{name}_w{width}_s{seed}_mac_full" / "state.pt"


def _load_model(path: Path, width: int, device: str) -> VelocityMLP:
    """EN: evaluation EMA from a Section 4 `mac_full` state. CN: 从 Section 4 `mac_full` 状态载入评估 EMA。"""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = VelocityMLP(dim=2, hidden=int(width))
    model.load_state_dict(payload["ema"])
    return model.eval().to(device)


def _pool(name: str, seed: int, count: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """EN: a fixed `count`-point pool from the same stream as the Section 4 run. CN: 与 Section 4 同流的固定 pool。"""
    if count > 256:
        raise ValueError("the gate batch is 256 points; use --pool <= 256")
    streams = _streams_for(name, int(seed))
    data = _data_for(name)
    x0_np, x1_np, _ = _step_batch(streams, data, 0)
    x0 = torch.as_tensor(x0_np[:count], dtype=torch.float32, device=device)
    x1 = torch.as_tensor(x1_np[:count], dtype=torch.float32, device=device)
    return x0, x1


@torch.no_grad()
def _plan(cost: torch.Tensor, solver: str, device: str) -> tuple[torch.Tensor, float]:
    """EN: the coupling for one cost matrix; Sinkhorn matches `mac_full`, EMD is the exact batch plan.
    CN: 单个代价矩阵的耦合；Sinkhorn 与 `mac_full` 一致，EMD 为精确批计划。"""
    if solver == "sinkhorn":
        plan, _, iterations = _sinkhorn_log(cost, REG, ITERS)
        return plan.float(), float(iterations)
    if solver == "emd":
        plan = torch.from_numpy(_emd_plan(cost.double())).to(device).float()
        return plan, 0.0
    raise ValueError(f"unknown solver: {solver!r}")


def _sampled(x0: torch.Tensor, x1: torch.Tensor, plan: torch.Tensor, exact: torch.Tensor, *,
             name: str, width: int, seed: int, points: int, solver: str, device: str,
             samples: int) -> dict[str, float]:
    """EN: metrics of the columns actually sampled from a plan. CN: 从计划中实际采样的列指标。"""
    values: list[dict[str, float]] = []
    for sample in range(int(samples)):
        generator = torch.Generator(device=device).manual_seed(
            seed_int(STUDY, name, int(width), int(seed), int(points), solver, int(sample)))
        columns = torch.multinomial(plan, 1, generator=generator).squeeze(1)
        values.append(_plan_props(x0, x1, columns, exact))
    return {key: float(np.mean([value[key] for value in values])) for key in values[0]}


def _metrics(plan: torch.Tensor, cost: torch.Tensor, reference: torch.Tensor, w2_cost: torch.Tensor,
             x0: torch.Tensor, x1: torch.Tensor, exact: torch.Tensor, *, name: str, width: int,
             seed: int, points: int, solver: str, device: str, samples: int) -> dict[str, float]:
    """EN: plan-level and sampled-column metrics for one (K, solver). CN: 单个 (K,solver) 的计划与采样指标。"""
    plan = plan.float()
    reference = reference.float()
    entropy = float(-(plan * torch.log(plan.clamp_min(1e-12))).sum() / math.log(plan.shape[0] ** 2))
    sampled = _sampled(x0, x1, plan, exact, name=name, width=width, seed=seed, points=points,
                       solver=solver, device=device, samples=samples)
    return {
        "plan_entropy": entropy,
        "plan_top1_agreement": float((plan.argmax(1) == reference.argmax(1)).float().mean()),
        "plan_tv": float(0.5 * (plan - reference).abs().sum()),
        "expected_mac": float((plan.double() * cost.double()).sum()),
        "expected_w2": float((plan.double() * w2_cost).sum()),
        "sampled_distinct": sampled["plan_distinct"],
        "sampled_msd": sampled["plan_msd"],
        "sampled_w2_agreement": sampled["plan_w2_agreement"],
    }


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="MAC time-integration diagnostic")
    parser.add_argument("--instances", nargs="+", default=list(INSTANCES))
    parser.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--pool", type=int, default=POOL)
    parser.add_argument("--time-points", type=int, nargs="+", default=list(TIME_POINTS))
    parser.add_argument("--solvers", nargs="+", default=list(SOLVERS))
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINTS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if sorted(set(args.time_points)) != sorted(args.time_points):
        raise ValueError("time points must be unique")
    if 2 not in args.time_points:
        raise ValueError("include K=2: it is the endpoint baseline")
    for solver in args.solvers:
        if solver not in SOLVERS:
            raise ValueError(f"unknown solver: {solver!r}")
    args.out.mkdir(parents=True, exist_ok=True)
    log = RunLog(args.out / "run.log")
    commit = _commit()
    records: list[RunRecord] = []
    reference_points = max(16, max(args.time_points))
    for name in args.instances:
        for width in args.widths:
            checkpoint = _checkpoint(args.checkpoint_root, name, int(width), int(args.seed))
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"missing {checkpoint}; train it first with:\n"
                    f"  python -m experiments.studies.flow_matching_headroom.level0_section4 --run "
                    f"--targets {name} --widths {width} --seeds {args.seed} --arms mac_full")
            model = _load_model(checkpoint, int(width), args.device)
            x0, x1 = _pool(name, int(args.seed), int(args.pool), args.device)
            w2_cost = _gram(x0, x1)
            exact = _w2_columns(x0, x1)
            points = sorted(set([*args.time_points, reference_points]))
            costs = {k: _mac_cost(model, x0, x1, int(k), args.device) for k in points}
            if 2 in costs:
                difference = float((costs[2] - _mac_error_matrix(model, x0, x1)).abs().max())
                log.line(f"{name} w{width}: K=2 vs _mac_error_matrix max diff {difference:.3e}")
                if difference > 1e-3:
                    raise RuntimeError("K=2 generic cost does not match _mac_error_matrix")
            plans: dict[tuple[int, str], tuple[torch.Tensor, float]] = {}
            for k in points:
                for solver in args.solvers:
                    plan, iterations = _plan(costs[k], solver, args.device)
                    plans[(k, solver)] = (plan, iterations)
            for k in args.time_points:
                for solver in args.solvers:
                    plan, iterations = plans[(k, solver)]
                    reference, _ = plans[(reference_points, solver)]
                    metrics = _metrics(plan, costs[k], reference, w2_cost, x0, x1, exact,
                                       name=name, width=int(width), seed=int(args.seed), points=int(k),
                                       solver=solver, device=args.device, samples=int(args.samples))
                    metrics["cost_mean"] = float(costs[k].mean())
                    metrics["cost_std"] = float(costs[k].std())
                    metrics["sinkhorn_iters"] = iterations
                    records.append(RunRecord(
                        study=STUDY, geometry=name, arm=f"mac_full_k{k}_{solver}", k=2, m=int(args.pool),
                        draw=int(args.seed), metrics=metrics,
                        config={"stage": "mac_time", "instance": name, "width": int(width),
                                "seed": int(args.seed), "pool": int(args.pool), "time_points": int(k),
                                "solver": solver, "mac_reg_rel": REG, "sinkhorn_iters": ITERS,
                                "weights": "trapezoid", "reference_time_points": reference_points,
                                "checkpoint": str(checkpoint), "device": args.device,
                                "samples": int(args.samples), "commit": commit},
                        extra={}))
                    log.line(f"{name} w{width} K={k} {solver}: top1 {metrics['plan_top1_agreement']:.3f} "
                             f"TV {metrics['plan_tv']:.4f} E[W2] {metrics['expected_w2']:.4f} "
                             f"distinct {metrics['sampled_distinct']:.3f}")
            del model
    write_records(args.out / "records.json", records,
                  provenance={"question": "does the two-endpoint MAC cost change the coupling relative to "
                                          "a K-point trapezoid time integral?",
                              "protocol": "fixed 2-D mac_full EMA checkpoint, fixed pool, no training",
                              "time_points": list(args.time_points), "reference_time_points": reference_points,
                              "solver": list(args.solvers), "mac_reg_rel": REG, "sinkhorn_iters": ITERS,
                              "weights": "trapezoid", "pool": int(args.pool), "seed": int(args.seed),
                              "commit": commit})
    log.line(f"wrote {len(records)} records to {args.out / 'records.json'}")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
