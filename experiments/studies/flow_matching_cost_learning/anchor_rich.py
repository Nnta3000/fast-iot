"""
EN: Rich-cost plan-match screen for the teacher-anchor toy.  One teacher/plan; fit three cost families to the
    teacher plan on a 512-point fit split and evaluate the held-out 512-point split.  No flow is trained unless a
    family clears the plan-match gate; this is deliberately not a full run.

CN: teacher-anchor 玩具的富代价 plan-match 筛选。一个 teacher/计划；在 512 点拟合 split 上拟合三种代价族，在
    留出的 512 点 split 上评估。没有代价族通过 plan-match 门就不训练 flow；刻意不做全量运行。

    python -m experiments.studies.flow_matching_cost_learning.anchor_rich --targets two_moons --seed 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.harness.records import RunLog
from experiments.studies.flow_matching_cost_learning.anchor import _anchor, _sinkhorn_grad, _teacher

SPLIT = 512


class _L2Cost(nn.Module):
    """EN: raw squared Euclidean, no parameters. CN: 原始平方欧氏，无参数。"""

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        diff = a[:, None, :] - b[None, :, :]
        return (diff * diff).sum(-1)


class _MahalanobisCost(nn.Module):
    """EN: full linear Mahalanobis cost, `||a A^T - b A^T||^2`. CN: 全线性 Mahalanobis 代价。"""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.matrix = nn.Parameter(torch.eye(dimension))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        left = a @ self.matrix.T
        right = b @ self.matrix.T
        diff = left[:, None, :] - right[None, :, :]
        return (diff * diff).sum(-1)


class _RbfCost(nn.Module):
    """EN: ARD RBF kernel cost `2 - 2 k(a,b)`. CN: ARD RBF 核代价。"""

    def __init__(self, dimension: int, lengthscale: float) -> None:
        super().__init__()
        self.log_lengthscale = nn.Parameter(torch.full((dimension,), float(np.log(lengthscale))))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        lengthscale = torch.exp(self.log_lengthscale)
        scaled = (a[:, None, :] - b[None, :, :]) / lengthscale[None, None, :]
        kernel = torch.exp(-0.5 * (scaled * scaled).sum(-1))
        return 2.0 - 2.0 * kernel


class _MlpCost(nn.Module):
    """EN: small MLP feature map; `||f(a)-f(b)||^2`. CN: 小型 MLP 特征映射。"""

    def __init__(self, dimension: int, hidden: int = 32, out: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dimension, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, out))

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        left, right = self.net(a), self.net(b)
        diff = left[:, None, :] - right[None, :, :]
        return (diff * diff).sum(-1)


def _top1(plan: torch.Tensor, target: torch.Tensor) -> float:
    """EN: fraction of rows whose Sinkhorn argmax is the target partner. CN: Sinkhorn argmax 命中目标伙伴的行比例。"""
    return float((plan.argmax(1) == target.argmax(1)).float().mean())


def _fit(cost: nn.Module, noise: torch.Tensor, real: torch.Tensor, target: torch.Tensor, *, iterations: int,
         lr: float, weight_decay: float) -> tuple[float, float]:
    """EN: fit one cost to a target plan; return final fit top1 and loss. CN: 将代价拟合到目标计划，返回最终 top1 与 loss。"""
    optimiser = torch.optim.Adam(cost.parameters(), lr=lr) if list(cost.parameters()) else None
    target = target / target.sum()
    last_top1 = 0.0
    last_loss = float("nan")
    for _ in range(int(iterations)):
        matrix = cost(noise, real)
        plan, _, _ = _sinkhorn_grad(matrix, 0.1, 60)
        log_plan = torch.log(plan.clamp_min(1e-30))
        loss = -(target * log_plan).sum()
        if weight_decay:
            loss = loss + weight_decay * sum(parameter.square().mean() for parameter in cost.parameters())
        if optimiser is not None:
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
        last_top1 = _top1(plan, target)
        last_loss = float(loss.detach())
    return last_top1, last_loss


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="rich-cost plan-match screen")
    parser.add_argument("--targets", nargs="+", default=["two_moons"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-steps", type=int, default=10000)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--tag", default="anchor_rich")
    args = parser.parse_args(argv)
    out = Path("experiments/out/flow_matching_cost_learning") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    log = RunLog(out / "run.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in args.targets:
        teacher, teacher_seconds = _teacher(name, args.seed, steps=args.teacher_steps, device=device, log=log)
        noise, real, plan = _anchor(name, args.seed, teacher, device)
        full = torch.as_tensor(plan, dtype=torch.float32, device=device)
        columns = full.argmax(1).cpu().numpy()
        fit_rows = np.arange(SPLIT)
        hold_rows = np.arange(SPLIT, 1024)
        fit_cols = columns[fit_rows]
        hold_cols = columns[hold_rows]
        fit_target = torch.eye(SPLIT, device=device)
        hold_target = torch.eye(SPLIT, device=device)
        fit_noise, fit_real = noise[fit_rows], real[fit_cols]
        hold_noise, hold_real = noise[hold_rows], real[hold_cols]
        print(f"\n== {name} seed {args.seed} teacher {teacher_seconds:.1f}s")
        print(f"L2 fit/held top1: ", end="")
        l2 = _L2Cost().to(device)
        l2_fit, l2_loss = _fit(l2, fit_noise, fit_real, fit_target, iterations=1, lr=0.0, weight_decay=0.0)
        l2_plan, _, _ = _sinkhorn_grad(l2(hold_noise, hold_real), 0.1, 60)
        l2_hold = _top1(l2_plan, hold_target)
        print(f"{l2_fit:.3f} / {l2_hold:.3f}")
        for label, cost, lr, weight_decay in (
            ("mahalanobis", _MahalanobisCost(int(noise.shape[1])), 0.03, 0.0),
            ("ard_rbf", _RbfCost(int(noise.shape[1]), 1.0), 0.03, 0.0),
            ("mlp", _MlpCost(int(noise.shape[1])), 0.01, 1e-3),
        ):
            cost = cost.to(device)
            fit_top1, fit_loss = _fit(cost, fit_noise, fit_real, fit_target, iterations=args.iterations,
                                      lr=lr, weight_decay=weight_decay)
            hold_plan, _, _ = _sinkhorn_grad(cost(hold_noise, hold_real), 0.1, 60)
            hold_top1 = _top1(hold_plan, hold_target)
            print(f"{label:12s} fit {fit_top1:.3f}  held {hold_top1:.3f}  loss {fit_loss:.3f}")
        log.line(f"[{name}] seed {args.seed} rich plan-match done")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
