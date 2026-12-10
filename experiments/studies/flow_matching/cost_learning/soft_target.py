"""
EN: Joint soft-target OT-CFM on toys.  The cost is trainable; Sinkhorn gives a soft plan; each noise point is trained
    towards the plan-weighted average of real points.  The flow loss is differentiable through the plan, so the cost
    updates in the same step as the model.  A fixed-L2 soft-target arm is the control.

CN: 玩具上的联合 soft-target OT-CFM。代价可训练；Sinkhorn 给出软计划；每个噪声点向计划加权平均的真实点训练。
    flow loss 对计划可微，因此代价与模型同步更新。固定 L2 的 soft-target 臂作为控制。

    python -m experiments.studies.flow_matching.cost_learning.soft_target --targets two_moons --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch
from torch import nn

from experiments.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching.coupling.data import dataset
from experiments.studies.flow_matching.coupling.run import BATCH, LR, VelocityMLP
from experiments.studies.flow_matching.coupling.seeds import seed as seed_from
from experiments.studies.flow_matching.coupling.seeds import seed_int
from experiments.studies.flow_matching.cost_learning.anchor import _sinkhorn_grad
from experiments.studies.flow_matching.cost_learning.run import OUT, _commit, evaluate

TRAIN_POINTS = 8192


class _Cost(nn.Module):
    """EN: cost matrix from two batches; `l2` has no parameters, `diag`/`maha` do. CN: 两批点的代价矩阵。"""

    def __init__(self, kind: str, dimension: int) -> None:
        super().__init__()
        self.kind = kind
        self.dimension = dimension
        if kind == "diag":
            self.theta = nn.Parameter(torch.zeros(dimension))
        elif kind == "maha":
            self.matrix = nn.Parameter(torch.eye(dimension))
        elif kind != "l2":
            raise ValueError(kind)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        if self.kind == "l2":
            diff = a[:, None, :] - b[None, :, :]
            return (diff * diff).sum(-1)
        if self.kind == "diag":
            weights = torch.exp(self.theta)
            diff = a[:, None, :] - b[None, :, :]
            return (diff * diff * weights).sum(-1)
        left, right = a @ self.matrix.T, b @ self.matrix.T
        diff = left[:, None, :] - right[None, :, :]
        return (diff * diff).sum(-1)

    def regulariser(self) -> float | torch.Tensor:
        """EN: keep learned costs near L2. CN: 让学习代价靠近 L2。"""
        if self.kind == "diag":
            return 1e-3 * (self.theta.square().mean())
        if self.kind == "maha":
            return 1e-3 * ((self.matrix - torch.eye(self.dimension, device=self.matrix.device)).square().mean())
        return 0.0


def _train(name: str, seed: int, kind: str, *, steps: int, device: str, log: RunLog
           ) -> tuple[VelocityMLP, _Cost, dict[str, float]]:
    """EN: joint soft-target training. CN: 联合 soft-target 训练。"""
    data = dataset(name, TRAIN_POINTS, 10001)
    torch.manual_seed(seed_int(name, "soft", seed))
    model = VelocityMLP(int(data.shape[1])).to(device)
    cost = _Cost(kind, int(data.shape[1])).to(device)
    groups = [{"params": model.parameters(), "lr": LR}]
    if list(cost.parameters()):
        groups.append({"params": cost.parameters(), "lr": 1e-2})
    optimiser = torch.optim.Adam(groups)
    rng = np.random.default_rng(seed_from(name, "soft", seed))
    started = time.perf_counter()
    coupling_seconds = 0.0
    for _ in range(int(steps)):
        x0 = torch.as_tensor(rng.normal(size=(BATCH, data.shape[1])), dtype=torch.float32, device=device)
        x1 = torch.as_tensor(data[rng.integers(0, len(data), size=BATCH)], dtype=torch.float32, device=device)
        coupling_started = time.perf_counter()
        plan, _, _ = _sinkhorn_grad(cost(x0, x1), 0.1, 60)
        soft_x1 = plan @ x1
        coupling_seconds += time.perf_counter() - coupling_started
        t = torch.rand(BATCH, 1, device=device)
        x_t = (1.0 - t) * x0 + t * soft_x1
        loss = ((model(x_t, t) - (soft_x1 - x0)) ** 2).mean() + cost.regulariser()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    seconds = time.perf_counter() - started
    log.line(f"[{name}] soft_{kind} s{seed}: {seconds:.1f}s, coupling {coupling_seconds:.1f}s")
    params = {f"cost_{name}": float(value.detach().cpu().mean()) for name, value in cost.named_parameters()}
    return model, cost, {"train_seconds": seconds, "coupling_seconds": coupling_seconds, **params}


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="joint soft-target toy cost learning")
    parser.add_argument("--targets", nargs="+", default=["two_moons"])
    parser.add_argument("--costs", nargs="+", default=["l2", "diag", "maha"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--tag", default="soft_target")
    args = parser.parse_args(argv)
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = []
    for name in args.targets:
        for kind in args.costs:
            for seed in args.seeds:
                model, cost, info = _train(name, seed, kind, steps=args.steps, device=device, log=log)
                for row in evaluate(model, name=name, seed=seed, device=device):
                    records.append(RunRecord(
                        study="flow_matching_cost_learning", geometry=name, arm=f"soft_{kind}",
                        k=int(model.dim), m=BATCH, draw=seed,
                        metrics={**row, **info},
                        config={"stage": "soft_target", "dataset": name, "cost": kind, "seed": seed,
                                "steps": args.steps, "batch": BATCH, "sampler": "euler",
                                "nfe": int(row["nfe"]), "device": device, "commit": _commit()},
                        extra={}))
    write_records(out_dir / "records.json", records,
                  provenance={"question": "does a jointly trained cost help a soft-target OT-CFM?",
                              "costs": args.costs, "targets": args.targets, "seeds": args.seeds,
                              "steps": args.steps, "note": "soft plan target; model and cost updated together",
                              "commit": _commit()})
    log.line(f"soft-target done: {len(records)} records")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
