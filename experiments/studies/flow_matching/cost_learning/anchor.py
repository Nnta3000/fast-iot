"""
EN: Toy inverse-OT anchor test.  A teacher (independent CFM, 10k) defines a noise -> real-data plan using exact OT on
    the teacher endpoints.  A low-dimensional diagonal cost is fitted to that plan with a plan-level Sinkhorn loss,
    then frozen and used to train a student.  The target is a non-L2 pairing, unlike the earlier fixed-cost screens.

CN: 玩具 inverse-OT anchor 测试。teacher（独立 CFM，10k）用 teacher 终点到真实数据的精确 OT 定义一个 noise -> data
    计划；用 plan-level Sinkhorn loss 拟合低维对角代价，冻结后用该代价训练 student。目标是 non-L2 配对，与之前的
    固定代价筛选不同。

    python -m experiments.studies.flow_matching.cost_learning.anchor --targets two_moons --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import ot
import torch

from experiments.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching.coupling.data import dataset
from experiments.studies.flow_matching.coupling.run import BATCH, LR, VelocityMLP
from experiments.studies.flow_matching.coupling.seeds import seed as seed_from
from experiments.studies.flow_matching.coupling.seeds import seed_int
from experiments.studies.flow_matching.cost_learning.run import OUT, _Features, _commit, _sqdist, _step, evaluate, train

N_ANCHOR = 1024
TEACHER_STEPS = 50


def _teacher(name: str, seed: int, *, steps: int, device: str, log: RunLog) -> tuple[VelocityMLP, float]:
    """EN: train an independent teacher. CN: 训练一个独立 teacher。"""
    data = dataset(name, 8192, 10001)
    torch.manual_seed(seed_int(name, "anchor-teacher", seed))
    model = VelocityMLP(int(data.shape[1])).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed_from(name, "anchor-teacher", seed))
    started = time.perf_counter()
    for _ in range(int(steps)):
        x0 = torch.as_tensor(rng.normal(size=(BATCH, data.shape[1])), dtype=torch.float32, device=device)
        x1 = torch.as_tensor(data[rng.integers(0, len(data), size=BATCH)], dtype=torch.float32, device=device)
        _step(model, optimiser, x0, x1)
    seconds = time.perf_counter() - started
    log.line(f"[{name}] teacher s{seed}: {seconds:.1f}s")
    return model, seconds


@torch.no_grad()
def _endpoints(model: VelocityMLP, noise: torch.Tensor, *, steps: int) -> torch.Tensor:
    """EN: Euler teacher endpoints for a fixed noise set. CN: 固定噪声集上的 Euler teacher 终点。"""
    x = noise.clone()
    for step in range(int(steps)):
        t = torch.full((x.shape[0], 1), step / float(steps), device=x.device)
        x = x + model(x, t) / float(steps)
    return x


def _anchor(name: str, seed: int, teacher: VelocityMLP, device: str) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """EN: fixed noise/data anchor and the teacher-routed exact OT plan. CN: 固定 noise/data anchor 与 teacher-routed 精确 OT 计划。"""
    data = dataset(name, 8192, 10001)
    rng = np.random.default_rng(seed_from(name, "anchor-plan", seed))
    noise = torch.as_tensor(rng.normal(size=(N_ANCHOR, data.shape[1])), dtype=torch.float32, device=device)
    real = torch.as_tensor(data[:N_ANCHOR], dtype=torch.float32, device=device)
    ends = _endpoints(teacher, noise, steps=TEACHER_STEPS)
    cost = _sqdist(ends, real)
    side = N_ANCHOR
    mass = np.full(side, 1.0 / side, dtype=np.float64)
    plan = np.asarray(ot.emd(mass, mass, cost.cpu().numpy(), numItermax=2_000_000))
    return noise, real, plan


def _sinkhorn_grad(cost: torch.Tensor, rel_reg: float, iters: int, tol: float = 1e-3, check: int = 20
                    ) -> tuple[torch.Tensor, float, int]:
    """EN: differentiable log-domain Sinkhorn (the CIFAR helper is under `no_grad`). CN: 可微对数域 Sinkhorn。"""
    side = int(cost.shape[0])
    centred = cost - cost.mean(1, keepdim=True) - cost.mean(0, keepdim=True) + cost.mean()
    eps = float(rel_reg) * float(centred.detach().std().clamp_min(1e-12))
    kernel = -centred / eps
    log_mass = -math.log(side)
    u = torch.zeros(side, dtype=cost.dtype, device=cost.device)
    v = torch.zeros(side, dtype=cost.dtype, device=cost.device)
    iteration = 0
    for iteration in range(1, int(iters) + 1):
        u = log_mass - torch.logsumexp(kernel + v[None, :], dim=1)
        v = log_mass - torch.logsumexp(kernel + u[:, None], dim=0)
        if iteration % check == 0:
            plan = torch.exp(kernel + u[:, None] + v[None, :])
            if float((plan.sum(1) - 1.0 / side).detach().abs().sum()) < tol:
                break
    plan = torch.exp(kernel + u[:, None] + v[None, :])
    error = float((plan.sum(1) - 1.0 / side).detach().abs().sum())
    total = float(plan.detach().sum())
    if not (math.isfinite(error) and math.isfinite(total) and abs(total - 1.0) < 1e-2):
        raise FloatingPointError(f"Sinkhorn plan invalid: sum {total}, error {error}, eps {eps}")
    return plan, error, iteration


def _fit_cost(noise: torch.Tensor, real: torch.Tensor, plan: np.ndarray, *, iterations: int,
              device: str) -> tuple[torch.Tensor, dict[str, float]]:
    """EN: fit positive diagonal weights so Sinkhorn(C_w) matches the anchor plan. CN: 拟合正对角权重，使 Sinkhorn(C_w) 匹配 anchor 计划。"""
    target = torch.as_tensor(plan, dtype=torch.float32, device=device)
    dimension = int(noise.shape[1])
    theta = torch.zeros(dimension, requires_grad=True, device=device)
    optimiser = torch.optim.Adam([theta], lr=0.05)
    best = None
    for _ in range(int(iterations)):
        weights = torch.nn.functional.softplus(theta) + 0.1
        diff = noise[:, None, :] - real[None, :, :]
        cost = (diff * diff * weights).sum(-1)
        sinkhorn, error, _ = _sinkhorn_grad(cost, 0.1, 60)
        log_plan = torch.log(sinkhorn.clamp_min(1e-30))
        loss = -(target * log_plan).sum() + 0.01 * ((weights - 1.0) ** 2).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        top1 = float((sinkhorn.argmax(1) == target.argmax(1)).float().mean())
        if best is None or top1 > best[0]:
            best = (top1, weights.detach().clone(), float(error))
    assert best is not None
    weights = best[1] / best[1].mean()
    return weights, {"plan_top1": best[0], "sinkhorn_error": best[2]}


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="toy inverse-OT teacher-anchor test")
    parser.add_argument("--targets", nargs="+", default=["two_moons"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--anchor-iterations", type=int, default=60)
    parser.add_argument("--tag", default="anchor")
    args = parser.parse_args(argv)
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = []
    for name in args.targets:
        for seed in args.seeds:
            teacher, teacher_seconds = _teacher(name, seed, steps=args.steps, device=device, log=log)
            noise, real, plan = _anchor(name, seed, teacher, device)
            weights, match = _fit_cost(noise, real, plan, iterations=args.anchor_iterations, device=device)
            log.line(f"[{name}] anchor s{seed}: top1 {match['plan_top1']:.3f} weights {weights.cpu().numpy().round(3).tolist()}")
            data = dataset(name, 8192, 10001)
            features = _Features("diag", data, device, weights=tuple(float(v) for v in weights.cpu().numpy()))
            model, info = train(name, seed, cost_name="anchor_diag", steps=args.steps, device=device, log=log,
                                features=features)
            for row in evaluate(model, name=name, seed=seed, device=device):
                records.append(RunRecord(
                    study="flow_matching_cost_learning", geometry=name, arm="cost_anchor_diag",
                    k=int(model.dim), m=BATCH, draw=seed,
                    metrics={**row, **info, **match, "teacher_seconds": teacher_seconds,
                             "anchor_weights": float(np.mean(weights.cpu().numpy()))},
                    config={"stage": "teacher_anchor", "dataset": name, "cost": "anchor_diag", "seed": seed,
                            "steps": args.steps, "batch": BATCH, "sampler": "euler",
                            "nfe": int(row["nfe"]), "teacher_steps": TEACHER_STEPS,
                            "anchor_size": N_ANCHOR, "device": device, "commit": _commit()},
                    extra={}))
    write_records(out_dir / "records.json", records,
                  provenance={"question": "can a low-dimensional cost match a teacher-routed OT plan and train a flow?",
                              "coupling": "exact OT on the learned diagonal cost, batch 256",
                              "targets": args.targets, "seeds": args.seeds, "steps": args.steps,
                              "teacher_steps": TEACHER_STEPS, "anchor_size": N_ANCHOR,
                              "note": "plan-level anchor; not sampled-pair gradient", "commit": _commit()})
    log.line(f"anchor test done: {len(records)} records")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
