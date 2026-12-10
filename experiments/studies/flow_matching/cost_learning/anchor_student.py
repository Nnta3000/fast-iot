"""
EN: One direct student run with the best rich cost from the plan-match screen (Mahalanobis).  The cost is fitted to
    the teacher plan on the 512-point fit split, frozen, then used in the ordinary OT-CFM batch loop; seed 0 only.
    This is the direct flow evaluation, not another plan-match diagnostic.

CN: 用 plan-match 筛选中最好的富代价（Mahalanobis）直接训练一个 student。代价在 512 点拟合 split 上拟合到
    teacher 计划，冻结后用于普通 OT-CFM batch loop；仅 seed 0。这是直接的 flow 评估，不是另一个 plan-match 诊断。

    python -m experiments.studies.flow_matching.cost_learning.anchor_student --targets two_moons --seed 0
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from experiments.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching.cost_learning.anchor import _anchor, _sinkhorn_grad, _teacher
from experiments.studies.flow_matching.cost_learning.anchor_rich import SPLIT, _fit, _MahalanobisCost
from experiments.studies.flow_matching.cost_learning.run import OUT, _commit, evaluate, train
from experiments.studies.flow_matching.coupling.run import BATCH


class _LinearFeatures:
    """EN: feature map `x -> x A^T` for a frozen Mahalanobis matrix. CN: 冻结 Mahalanobis 矩阵的线性特征映射。"""

    def __init__(self, matrix: torch.Tensor) -> None:
        self.matrix = matrix.detach()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """EN: transform points. CN: 变换点。"""
        return x @ self.matrix.T


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="one rich-cost student")
    parser.add_argument("--targets", nargs="+", default=["two_moons"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--teacher-steps", type=int, default=10000)
    parser.add_argument("--anchor-iterations", type=int, default=60)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--tag", default="anchor_student")
    args = parser.parse_args(argv)
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = []
    for name in args.targets:
        teacher, teacher_seconds = _teacher(name, args.seed, steps=args.teacher_steps, device=device, log=log)
        noise, real, plan = _anchor(name, args.seed, teacher, device)
        full = torch.as_tensor(plan, dtype=torch.float32, device=device)
        columns = full.argmax(1).cpu().numpy()
        fit_rows = np.arange(SPLIT)
        hold_rows = np.arange(SPLIT, 1024)
        fit_cols, hold_cols = columns[fit_rows], columns[hold_rows]
        fit_noise, fit_real = noise[fit_rows], real[fit_cols]
        hold_noise, hold_real = noise[hold_rows], real[hold_cols]
        fit_target = torch.eye(SPLIT, device=device)
        hold_target = torch.eye(SPLIT, device=device)
        cost = _MahalanobisCost(int(noise.shape[1])).to(device)
        fit_top1, fit_loss = _fit(cost, fit_noise, fit_real, fit_target, iterations=args.anchor_iterations,
                                  lr=0.03, weight_decay=0.0)
        hold_plan, _, _ = _sinkhorn_grad(cost(hold_noise, hold_real), 0.1, 60)
        hold_top1 = float((hold_plan.argmax(1) == hold_target.argmax(1)).float().mean())
        log.line(f"[{name}] anchor mahalanobis s{args.seed}: fit top1 {fit_top1:.3f}, held {hold_top1:.3f}, "
                 f"loss {fit_loss:.3f}")
        features = _LinearFeatures(cost.matrix)
        model, info = train(name, args.seed, cost_name="anchor_mahalanobis", steps=args.steps, device=device,
                            log=log, features=features)
        for row in evaluate(model, name=name, seed=args.seed, device=device):
            records.append(RunRecord(
                study="flow_matching_cost_learning", geometry=name, arm="cost_anchor_mahalanobis",
                k=int(model.dim), m=BATCH, draw=args.seed,
                metrics={**row, **info, "plan_top1_fit": fit_top1, "plan_top1_held": hold_top1,
                         "teacher_seconds": teacher_seconds},
                config={"stage": "anchor_student", "dataset": name, "cost": "anchor_mahalanobis",
                        "seed": args.seed, "steps": args.steps, "batch": BATCH, "sampler": "euler",
                        "nfe": int(row["nfe"]), "teacher_steps": args.teacher_steps,
                        "anchor_size": 1024, "device": device, "commit": _commit()},
                extra={}))
    write_records(out_dir / "records.json", records,
                  provenance={"question": "does the teacher-plan Mahalanobis cost improve OT-CFM directly?",
                              "coupling": "exact OT on the learned Mahalanobis cost, batch 256",
                              "targets": args.targets, "seed": args.seed, "steps": args.steps,
                              "note": "one seed; direct flow evaluation; not a plan-match diagnostic",
                              "commit": _commit()})
    log.line(f"anchor student done: {len(records)} records")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
