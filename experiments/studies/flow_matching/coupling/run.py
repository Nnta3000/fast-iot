"""
EN: **Does the coupling pool size matter for flow matching? A controlled study, v2.**

    Fixed: training batch 256, an MLP velocity field, the standard CFM loss. Varied: the coupling only. Arms are
    `independent`, `fixed_random` (fixed noise + fixed permutation, the control for `global_ot`), `ot_pool` at
    B = 256 (and B = 1024 on the 2-D targets only), and `global_ot` (one plan over the whole training set).

    v2 changes requested by the review: the primary metric is the **sliced 2-Wasserstein** (512 projections, 4 096
    samples), with the energy distance as a second, and a **fresh 4 096-point true sample** as the reference; the
    exact 1 024-point W2 is kept only as a bridge to v1, because it is biased below the finite-sample "floor". NFE is
    reported at Euler 1/2/5/10/50 and RK4 4/8/20/48, and the **straightness of the learned trajectories**
    (displacement / path length, 1 = straight) is measured. A d = 8 and a d = 32 Gaussian mixture are added, with
    mode weights, per-mode mean and covariance errors.

    This is scalable exact forward OT with HELLO as the eventual solver; not an inverse-OT experiment.

CN: **耦合池规模对 flow matching 是否有影响？受控研究 v2。** 固定训练批 256、MLP 速度场、标准 CFM 损失；只变耦合。
    按评审意见：主指标改为**切片 2-Wasserstein**（512 个投影、4 096 个样本），能量距离为第二指标，参照为**新的 4 096 点
    真实样本**；精确 1 024 点 W2 只保留为与 v1 的桥接（它有低于有限样本下限的偏差）。NFE 报 Euler 1/2/5/10/50 与
    RK4 4/8/20/48，并测**学到的轨迹的直线度**（位移/路径长度，1 为直线）。新增 d=8 与 d=32 高斯混合，报模态权重、逐模态
    均值与协方差误差。这是可扩展精确前向 OT（HELLO 为未来求解器），不是 inverse-OT 实验。

    python -m experiments.studies.flow_matching.coupling.run --mode precompute --workers 4
    python -m experiments.studies.flow_matching.coupling.run --mode train
    python -m experiments.studies.flow_matching.coupling.run --mode evaluate
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.records import RunLog, RunRecord, write_records
from flow_matching.couplings.store import (
    PairStore,
    build_pairs,
    load_store,
    pair_path,
    precheck,
)
from flow_matching.compat import EVAL_POINTS, VelocityMLP, train_cfm
from flow_matching.compat import energy as _energy
from flow_matching.compat import mode_metrics as _mode_metrics
from flow_matching.compat import rollout as _rollout
from flow_matching.compat import sliced_w2 as _sliced_w2
from flow_matching.compat import wasserstein2 as _wasserstein2
from flow_matching.data.study import DATASETS, dataset

OUT = Path("experiments/out/flow_matching")
PAIRS = OUT / "pairs"
TRAIN_POINTS = 8192
EXACT_POINTS = 1024
BATCH = 256
HIDDEN = 128
LR = 1e-3
EULER_NFE = (1, 2, 5, 10, 50)
RK4_NFE = (4, 8, 20, 48)
CHEAP_ARMS = (("independent", 0), ("fixed_random", 0), ("ot_pool", 256), ("global_ot", 0))
POOL_ARMS = (("ot_pool", 1024),)
SEEDS = {"eight_gaussians": 10, "two_moons": 10, "mixture_d8": 5, "mixture_d32": 5}
TWO_D = ("eight_gaussians", "two_moons")


def _arm_name(arm: str, pool: int) -> str:
    """EN: the record/arm label. CN: 记录里的臂名。"""
    return f"{arm}_B{pool}" if arm == "ot_pool" else arm


def _checkpoint(root: Path, dataset_name: str, arm: str, pool: int, seed: int, steps: int) -> Path:
    """EN: one checkpoint per run. CN: 每次运行一个检查点。"""
    return root / f"{dataset_name}_{_arm_name(arm, pool)}_s{seed}_t{steps}.pt"


def _precompute_task(payload: tuple[str, str, int, int, int]) -> str:
    """EN: one precompute job in its own process. CN: 独立进程中的一个预计算任务。"""
    dataset_name, arm, pool, seed, steps = payload
    data = dataset(dataset_name, TRAIN_POINTS, 10001)
    path = build_pairs(dataset=dataset_name, arm=arm, pool=pool, seed=seed, steps=steps,
                       batch=BATCH, data=data, out_root=PAIRS)
    return f"{dataset_name} {arm} B{pool} s{seed} -> {path.name}"


def _precompute(workers: int, steps_long: int, steps_short: int, targets: list[str]) -> None:
    """EN: build every missing pair file in parallel. CN: 并行构建所有缺失的配对文件。"""
    payloads = []
    for dataset_name in targets:
        for arm, pool in CHEAP_ARMS:
            for seed in range(SEEDS[dataset_name]):
                payloads.append((dataset_name, arm, pool, seed, steps_long))
        if dataset_name in TWO_D:
            for arm, pool in POOL_ARMS:
                for seed in range(3):
                    payloads.append((dataset_name, arm, pool, seed, steps_short))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        for message in pool.map(_precompute_task, payloads):
            print(message, flush=True)
    print(f"{len(payloads)} jobs in {time.perf_counter() - started:.1f}s", flush=True)


def _precheck_records(log: RunLog, targets: list[str]) -> list[RunRecord]:
    """EN: run the coupling diagnostic on each target. CN: 在每个目标上运行耦合诊断。"""
    rows: list[RunRecord] = []
    for dataset_name in targets:
        data = dataset(dataset_name, TRAIN_POINTS, 10001)
        for item in precheck(dataset=dataset_name, data=data, pools=(256, 1024), draws=20):
            log.line(f"[precheck] {item.dataset} B={item.pool}: differing={item.differing:.3f} "
                     f"msd {item.msd_local:.3f} vs {item.msd_global:.3f} gap={item.cost_gap:+.1%}")
            rows.append(RunRecord(
                study="flow_matching_precheck", geometry=item.dataset, arm=f"pool{item.pool}",
                k=int(data.shape[1]), m=TRAIN_POINTS, draw=0,
                metrics={"differing": item.differing, "msd_local": item.msd_local,
                         "msd_global": item.msd_global, "cost_gap": item.cost_gap},
                config={"mode": "precheck", "pool": item.pool, "draws": 20}, extra={}))
    return rows


def _train_records(log: RunLog, *, root: Path, steps_long: int, steps_short: int, device: str,
                   targets: list[str]) -> list[RunRecord]:
    """EN: train every run, save its checkpoint, and record the timing. CN: 训练每个运行、保存检查点并记录耗时。"""
    records: list[RunRecord] = []
    for dataset_name in targets:
        data = dataset(dataset_name, TRAIN_POINTS, 10001)
        runs = [(arm, pool, seed, steps) for arm, pool in CHEAP_ARMS
                for seed in range(SEEDS[dataset_name]) for steps in (steps_long, steps_short)]
        if dataset_name in TWO_D:
            runs += [(arm, pool, seed, steps_short) for arm, pool in POOL_ARMS for seed in range(3)]
        for arm, pool, seed, steps in runs:
            if arm == "independent":
                store = PairStore(arm=arm, seed=seed, dataset=dataset_name, pool=0, batch=BATCH,
                                  dim=int(data.shape[1]), plan_seconds=0.0,
                                  rows=np.zeros((0, 0)), cols=np.zeros((0, 0)),
                                  fixed_noise=None, permutation=None)
            else:
                store_steps = steps_long if (arm, pool) in CHEAP_ARMS else steps
                path = pair_path(PAIRS, dataset_name, arm, pool, seed, store_steps)
                store = load_store(dataset=dataset_name, arm=arm, pool=pool, seed=seed,
                                   steps=store_steps, batch=BATCH, dim=int(data.shape[1]), path=path)
            checkpoint = _checkpoint(root, dataset_name, arm, pool, seed, steps)
            _, train_seconds = train_cfm(dataset_name, arm, pool, seed, steps, data, store, device, checkpoint)
            records.append(RunRecord(
                study="flow_matching", geometry=dataset_name, arm=_arm_name(arm, pool),
                k=int(data.shape[1]), m=BATCH, draw=seed,
                metrics={"train_seconds": train_seconds, "plan_seconds": float(store.plan_seconds),
                         "coupling_share": float(store.plan_seconds / max(1e-9, store.plan_seconds + train_seconds))},
                config={"steps": steps, "pool": pool, "arm": arm, "seed": seed, "dataset": dataset_name,
                        "batch": BATCH, "hidden": HIDDEN, "lr": LR},
                extra={"checkpoint": str(checkpoint)}))
            log.line(f"[train] {dataset_name} {_arm_name(arm, pool)} s{seed} t{steps}: "
                     f"{train_seconds:.1f}s train + {store.plan_seconds:.1f}s plan")
    return records


def _evaluate_records(log: RunLog, *, root: Path, train: list[RunRecord], steps_long: int,
                      device: str) -> list[RunRecord]:
    """EN: reload every checkpoint and evaluate the NFE and straightness grid on fresh samples. CN: 重新载入每个检查点，在新样本上评估 NFE 与直线度网格。"""
    floor_by_dataset: dict[str, tuple[float, float, float]] = {}
    for dataset_name in {record.geometry for record in train}:
        first = dataset(dataset_name, EVAL_POINTS, 40001)
        second = dataset(dataset_name, EVAL_POINTS, 40002)
        exact_a = first[:EXACT_POINTS]
        exact_b = second[:EXACT_POINTS]
        floor_by_dataset[dataset_name] = (
            _sliced_w2(first, second, projections=512, seed=1),
            _energy(first[:2048], second[:2048]),
            _wasserstein2(exact_a, exact_b) if dataset_name in TWO_D else -1.0,
        )
    records: list[RunRecord] = []
    for entry in train:
        config = entry.config
        dataset_name = str(config["dataset"])
        arm = str(config["arm"])
        pool, seed, steps = int(str(config["pool"])), int(str(config["seed"])), int(str(config["steps"]))
        dim = int(entry.k)
        checkpoint = _checkpoint(root, dataset_name, arm, pool, seed, steps)
        payload = torch.load(checkpoint, map_location=device)
        model = VelocityMLP(int(payload["dim"])).to(device)
        model.load_state_dict(payload["state"])
        model.eval()
        held = dataset(dataset_name, EXACT_POINTS, 20001)
        fresh = dataset(dataset_name, EVAL_POINTS, 30001 + seed)
        floor_sw2, floor_energy, floor_w2 = floor_by_dataset[dataset_name]
        # EN: straightness once, from the 50-step Euler rollout. CN: 直线度只用 50 步 Euler 轨迹测一次。
        samples50, ratio = _rollout(model, nfe=50, sampler="euler", device=device, seed=seed + 1)
        weight_l1, mean_error, covariance_error = _mode_metrics(samples50, dim)
        sw2_at_ten = float("nan")
        for sampler, grid in (("euler", EULER_NFE), ("rk4", RK4_NFE)):
            for nfe in grid:
                samples, _ = _rollout(model, nfe=nfe, sampler=sampler, device=device, seed=seed + 1)
                metrics = {
                    "sw2": _sliced_w2(samples, fresh, projections=512, seed=seed + 2),
                    "floor_sw2": floor_sw2,
                    "straightness": ratio,
                }
                if sampler == "euler" and nfe == 10:
                    sw2_at_ten = metrics["sw2"]
                if sampler == "euler" and nfe in (1, 5, 50):
                    metrics["energy"] = _energy(samples[:1024], fresh[:1024])
                    metrics["floor_energy"] = floor_energy
                    metrics["mode_weight_l1"] = weight_l1
                    metrics["mode_mean_error"] = mean_error
                    metrics["mode_cov_error"] = covariance_error
                    if dataset_name in TWO_D:
                        metrics["w2_exact"] = _wasserstein2(samples[:EXACT_POINTS], held)
                        metrics["floor_w2"] = floor_w2
                records.append(RunRecord(
                    study="flow_matching", geometry=dataset_name, arm=_arm_name(arm, pool),
                    k=dim, m=BATCH, draw=seed, metrics=metrics,
                    config={"steps": steps, "pool": pool, "arm": arm, "seed": seed, "dataset": dataset_name,
                            "sampler": sampler, "nfe": nfe},
                    extra={}))
        log.line(f"[eval] {dataset_name} {_arm_name(arm, pool)} s{seed} t{steps}: "
                 f"sw2@euler10={sw2_at_ten:.4f} straightness={ratio:.3f}")
    return records


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="flow matching with coupling pools (v2)")
    parser.add_argument("--mode", required=True, choices=("precheck", "precompute", "train", "evaluate"))
    parser.add_argument("--steps-long", type=int, default=10000)
    parser.add_argument("--steps-short", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--targets", nargs="+", default=list(DATASETS))
    parser.add_argument("--tag", default="coupling_v2")
    args = parser.parse_args(argv)
    targets = [target for target in args.targets if target in DATASETS]
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    if args.mode == "precheck":
        records = _precheck_records(log, targets)
        write_records(out_dir / "precheck.json", records,
                      provenance={"question": "how far is a pool OT pairing from the global pairing?",
                                  "targets": targets, "pools": [256, 1024], "draws": 20})
    elif args.mode == "precompute":
        _precompute(int(args.workers), int(args.steps_long), int(args.steps_short), targets)
        records = []
    elif args.mode == "train":
        records = _train_records(log, root=out_dir, steps_long=int(args.steps_long),
                                 steps_short=int(args.steps_short), device=device, targets=targets)
        write_records(out_dir / "train.json", records,
                      provenance={"question": "train the coupling arms", "targets": targets,
                                  "batch": BATCH, "steps": [int(args.steps_short), int(args.steps_long)],
                                  "solver": "POT exact EMD (CPU); HELLO is not used on this machine"})
    else:
        train_path = out_dir / "train.json"
        train_records = json.loads(train_path.read_text())["records"]
        entries = [RunRecord(study=r["study"], geometry=r["geometry"], arm=r["arm"], k=r["k"], m=r["m"],
                             draw=r["draw"], metrics=r["metrics"], config=r["config"]) for r in train_records]
        records = _evaluate_records(log, root=out_dir, train=entries,
                                    steps_long=int(args.steps_long), device=device)
        write_records(out_dir / "eval.json", records,
                      provenance={"question": "sample quality and straightness at the NFE grid, v2 metric",
                                  "primary_metric": "sliced W2, 512 projections, 4096 generated vs a fresh 4096 true sample",
                                  "secondary": "energy distance (2048), exact W2 (1024) only on 2-D",
                                  "floor": "fresh true sample vs fresh true sample; exact W2 floor at 1024",
                                  "targets": targets})
    log.line(f"{args.mode} done in {time.perf_counter() - started:.1f}s; {len(records)} records")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
