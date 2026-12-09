"""
EN: **Inner cost-step diagnostic.** The 2-D learned-cost loop updates the cost once per flow-matching step.
    This script asks whether that is enough: at each flow step it performs `S = 1, 2, 5, 10` cost-optimizer
    steps on the same EMA error matrix, then recomputes the plan from the updated cost and trains the flow
    on it. It also runs matched-effective-learning-rate arms (`S=5` at `lr/5`, `S=10` at `lr/10`) so a gain
    from more steps can be separated from a gain from a larger effective step.

    MAC proper has no inner cost optimizer: its plan is a one-shot Sinkhorn/EMD solve from the current model,
    and 300 Sinkhorn iterations are already converged. The meaningful MAC analogue is plan reuse, not more
    inner cost steps; this study therefore uses the learned-cost loop, where more steps change the plan.

CN: **内层 cost-step 诊断。** 二维 learned-cost 循环每个 flow-matching 步只更新一次代价；本脚本问这是否足够：
    每个 flow 步在同一 EMA 误差矩阵上做 `S=1,2,5,10` 次代价优化，然后用更新后的代价重算计划并在其上训练 flow。
    另跑匹配有效学习率的臂（`S=5` 用 `lr/5`，`S=10` 用 `lr/10`），以区分“更多步”与“更大有效步长”。

    MAC 本身没有内层代价优化器：计划是当前模型的一次 Sinkhorn/EMD 解，300 次 Sinkhorn 已收敛。MAC 的有意义
    类比是计划复用，而不是更多内层 cost step；因此本 study 使用 learned-cost 循环。

    python -m experiments.studies.flow_matching_headroom.cost_steps.run --smoke
    python -m experiments.studies.flow_matching_headroom.cost_steps.run --resume
    python -m experiments.studies.flow_matching_headroom.cost_steps.analyse
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch

from experiments.harness.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching.seeds import seed_int
from experiments.studies.flow_matching_headroom.level0_gate import (
    EMA_DECAY,
    _cfm_step,
    _data_for,
    _initial_state,
    _step_batch,
    _streams_for,
)
from experiments.studies.flow_matching_headroom.level0_metrics import evaluate_model
from experiments.studies.flow_matching_headroom.level0_section4 import (
    COST_ITERS,
    MahalanobisCost,
    _commit,
    _mac_error_matrix,
    _optimizer_to,
    _sinkhorn_grad,
)

STUDY = "flow_matching_headroom_cost_steps"
OUT = Path("experiments/out/flow_matching_headroom/cost_steps")
INSTANCES = ("checkerboard4", "gaussians25")
WIDTH = 16
SEED = 0
STEPS = 10_000
BATCH = 256
PLAN_POOL = 128
PENALTY = 1e-2
NFE = (1, 2, 4, 8, 32)
ARMS = (
    ("maha_s1_lr1e-3", 1, 1e-3),
    ("maha_s2_lr1e-3", 2, 1e-3),
    ("maha_s5_lr1e-3", 5, 1e-3),
    ("maha_s10_lr1e-3", 10, 1e-3),
    ("maha_s5_lr2e-4", 5, 2e-4),
    ("maha_s10_lr1e-4", 10, 1e-4),
)


def _save_state(path: Path, payload: dict[str, object]) -> None:
    """EN: atomic state write. CN: 原子写状态。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _run_dir(out: Path, instance: str, width: int, seed: int, label: str) -> Path:
    """EN: one run directory. CN: 单次运行目录。"""
    return out / f"{instance}_w{width}_s{seed}_{label}"


def _run_one(instance: str, width: int, seed: int, label: str, inner_steps: int, cost_lr: float,
             *, steps: int, args: argparse.Namespace, device: str, log: RunLog) -> None:
    """EN: train one (instance, S, lr) run. CN: 训练一个 (instance,S,lr) 运行。"""
    out_dir = _run_dir(args.out, instance, width, seed, label)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.pt"
    log.line(f"[{label}] start {instance} w{width} s{seed}: S={inner_steps} lr={cost_lr:g} steps={steps}")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    state = _initial_state(instance, width, seed, "level0-model")
    model = state["model"].to(device)
    optimiser = state["optimiser"]
    ema = state["ema"]
    ema.model.to(device)
    _optimizer_to(optimiser, device)
    cost = MahalanobisCost().to(device)
    cost_opt = torch.optim.Adam(cost.parameters(), lr=float(cost_lr))
    generator = torch.Generator(device=device).manual_seed(seed_int(STUDY, instance, label, seed))
    streams = _streams_for(instance, seed)
    data = _data_for(instance)
    stats = {"plan_entropy_sum": 0.0, "drift_sum": 0.0, "distinct_sum": 0.0,
             "coupling_seconds": 0.0, "extra_forward_evals": 0.0}
    start = 0
    train_seconds = 0.0
    if args.resume and state_path.exists():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        start = int(saved["step"])
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        _optimizer_to(optimiser, device)
        ema.model.load_state_dict(saved["ema"])
        cost.load_state_dict(saved["cost"])
        cost_opt.load_state_dict(saved["cost_optimiser"])
        _optimizer_to(cost_opt, device)
        generator.set_state(saved["generator"])
        stats.update({key: float(value) for key, value in saved["stats"].items()})
        train_seconds = float(saved.get("train_seconds", 0.0))
        log.line(f"[{label}] resumed at step {start}")
    segment_started = time.perf_counter()
    for step in range(start, int(steps)):
        x0_np, x1_np, t_np = _step_batch(streams, data, step)
        x0 = torch.as_tensor(x0_np, dtype=torch.float32, device=device)
        x1 = torch.as_tensor(x1_np, dtype=torch.float32, device=device)
        t = torch.as_tensor(t_np, dtype=torch.float32, device=device)
        pool_x0 = x0[:PLAN_POOL]
        pool_x1 = x1[:PLAN_POOL]
        coupling_started = time.perf_counter()
        error = _mac_error_matrix(ema.model, pool_x0, pool_x1)
        error = ((error - error.mean()) / error.std().clamp_min(1e-6)).float()
        for _ in range(int(inner_steps)):
            matrix = cost(pool_x0, pool_x1)
            plan = _sinkhorn_grad(matrix, rel_reg=0.1, iters=COST_ITERS)
            loss = (plan * error).sum() + PENALTY * cost.penalty(pool_x0, pool_x1)
            cost_opt.zero_grad(set_to_none=True)
            loss.backward()
            cost_opt.step()
        with torch.no_grad():
            plan = _sinkhorn_grad(cost(pool_x0, pool_x1), rel_reg=0.1, iters=COST_ITERS)
            rows = torch.randint(0, PLAN_POOL, (BATCH,), generator=generator, device=device)
            columns = torch.multinomial(plan[rows], 1, generator=generator).squeeze(1)
            stats["plan_entropy_sum"] += float(
                -(plan * torch.log(plan.clamp_min(1e-12))).sum() / math.log(PLAN_POOL ** 2))
            stats["drift_sum"] += float(cost.drift(pool_x0, pool_x1))
            stats["distinct_sum"] += float(torch.unique(columns).numel()) / float(BATCH)
        _cfm_step(model, optimiser, pool_x0[rows], pool_x1[columns], t[rows])
        ema.update(model)
        stats["coupling_seconds"] += time.perf_counter() - coupling_started
        if (step + 1) % max(1, int(steps) // 10) == 0:
            log.line(f"[{label}] step {step + 1}/{steps} entropy {stats['plan_entropy_sum'] / (step + 1):.3f} "
                     f"drift {stats['drift_sum'] / (step + 1):.3f}")
        if (step + 1) % 1000 == 0 or (step + 1) == int(steps):
            train_seconds += time.perf_counter() - segment_started
            segment_started = time.perf_counter()
            _save_state(state_path, {"step": step + 1, "model": model.state_dict(),
                                     "optimiser": optimiser.state_dict(), "ema": ema.model.state_dict(),
                                     "cost": cost.state_dict(), "cost_optimiser": cost_opt.state_dict(),
                                     "generator": generator.get_state(), "stats": dict(stats),
                                     "train_seconds": train_seconds})
    train_seconds += time.perf_counter() - segment_started
    final_x0_np, final_x1_np, _ = _step_batch(streams, data, max(0, int(steps) - 1))
    final_x0 = torch.as_tensor(final_x0_np[:PLAN_POOL], dtype=torch.float32, device=device)
    final_x1 = torch.as_tensor(final_x1_np[:PLAN_POOL], dtype=torch.float32, device=device)
    metrics = {
        "train_seconds": train_seconds,
        "coupling_seconds": float(stats["coupling_seconds"]),
        "extra_forward_evals": 2.0,
        "cost_steps": float(inner_steps),
        "cost_lr": float(cost_lr),
        "penalty": PENALTY,
        "cost_iters": float(COST_ITERS),
        "plan_entropy_mean": float(stats["plan_entropy_sum"]) / max(1, int(steps)),
        "drift_mean": float(stats["drift_sum"]) / max(1, int(steps)),
        "drift_final": float(cost.drift(final_x0, final_x1)),
        "plan_distinct_mean": float(stats["distinct_sum"]) / max(1, int(steps)),
        "peak_gpu_allocated_gib": float(torch.cuda.max_memory_allocated() / 2**30)
        if device.startswith("cuda") else 0.0,
        "peak_gpu_reserved_gib": float(torch.cuda.max_memory_reserved() / 2**30)
        if device.startswith("cuda") else 0.0,
    }
    rows = evaluate_model(ema.model, instance, seed, device, nfes=NFE)
    commit = _commit()
    records: list[RunRecord] = []
    base_config = {"stage": "cost_steps", "instance": instance, "width": int(width), "seed": int(seed),
                   "steps": int(steps), "batch": BATCH, "pool": PLAN_POOL, "cost": "maha",
                   "penalty": PENALTY, "cost_steps": int(inner_steps), "cost_lr": float(cost_lr),
                   "cost_iters": COST_ITERS, "ema": EMA_DECAY, "commit": commit, "device": device}
    for row in rows:
        records.append(RunRecord(study=STUDY, geometry=instance, arm=label, k=2, m=BATCH, draw=int(seed),
                                 metrics={**row, **metrics, "width": float(width)},
                                 config={**base_config, "nfe": int(row["nfe"])}, extra={}))
    records.append(RunRecord(study=STUDY, geometry=instance, arm=label, k=2, m=BATCH, draw=int(seed),
                             metrics={**metrics, "width": float(width)},
                             config={**base_config, "nfe": 0}, extra={}))
    write_records(out_dir / "records.json", records,
                  provenance={"question": "is one cost/plan update per flow step sufficient in the 2-D "
                                          "learned-cost loop?",
                              "note": "plan-weighted MAC-error cost learning; not inverse-OT regret; "
                                      "S>1 inner cost steps; matched-LR arms separate step count from "
                                      "effective learning rate",
                              "cost": "full 2-D Mahalanobis", "penalty": PENALTY, "commit": commit})
    nfe4 = next(row for row in rows if int(row["nfe"]) == 4)
    log.line(f"[{label}] done: NFE4 {nfe4['in_support']:.3f}/{nfe4['coverage']:.3f} "
             f"exact W2 {nfe4['exact_w2']:.4f} train {train_seconds:.0f}s")


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="inner cost-step diagnostic")
    parser.add_argument("--instances", nargs="+", default=list(INSTANCES))
    parser.add_argument("--arms", nargs="+", default=[arm[0] for arm in ARMS])
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        args.steps, args.instances, args.arms = 50, ["checkerboard4"], ["maha_s2_lr1e-3"]
        args.out = Path("/tmp/opencode/cost_steps_smoke")
    selected = [arm for arm in ARMS if arm[0] in set(args.arms)]
    unknown = set(args.arms) - {arm[0] for arm in ARMS}
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    log = RunLog(args.out / "run.log")
    for instance in args.instances:
        for label, inner_steps, cost_lr in selected:
            out_dir = _run_dir(args.out, instance, int(args.width), int(args.seed), label)
            if args.resume and (out_dir / "records.json").exists():
                log.line(f"skip {instance} w{args.width} s{args.seed} {label}: records exist")
                continue
            _run_one(instance, int(args.width), int(args.seed), label, int(inner_steps), float(cost_lr),
                     steps=int(args.steps), args=args, device=args.device, log=log)
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
