"""
EN: **E2 toy tier (instrumented for E3): frequency-weighted W2 for flow matching.**

    Synthetic Gaussian random fields with a power-law spectrum (structured) and white noise (negative);
    MLP flow matching with exact minibatch/pool OT under several fixed linear costs. Every run saves its
    coupling and sample clouds so E3's D1/D2 diagnostics can be computed from the same runs.

    This is the toy tier only. No CIFAR, no learned cost, no E1.

CN: **E2 toy 层（为 E3 仪表化）：flow matching 的频率加权 W2。** 幂律谱高斯随机场（结构化）与白噪声（负例）；
    MLP flow matching，使用若干固定线性代价下的精确 minibatch/pool OT。每次运行保存耦合与样本云，供 E3 的
    D1/D2 诊断使用。仅 toy 层。

    python -m experiments.studies.flow_matching_frequency.toy --run
    python -m experiments.studies.flow_matching_frequency.toy --analyse
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import ot
import torch
from scipy.stats import spearmanr

from experiments.harness.records import RunRecord, write_records
from experiments.studies.flow_matching.run import VelocityMLP, _rollout, _sliced_w2
from experiments.studies.flow_matching.seeds import seed_int

OUT = Path("experiments/out/flow_matching_frequency")
INSTANCES = ("power64", "power256", "white64")
STEPS = 5000
BATCH = 128
POOL_MAX = 256
HIDDEN = 128
LR = 1e-3
SEEDS = (0, 1, 2, 3, 4)
NFE = (1, 2, 4, 8)
EVAL_POINTS = 512


@dataclass(frozen=True)
class Arm:
    """EN: one fixed linear cost and pool size. CN: 一个固定线性代价与池大小。"""
    name: str
    kind: str
    pool: int
    cutoff: float = 0.0


ARMS: tuple[Arm, ...] = (
    Arm("independent", "independent", 128),
    Arm("pixel_w2_128", "pixel", 128),
    Arm("pixel_w2_256", "pixel", 256),
    Arm("lowpass_c1_128", "lowpass", 128, 0.25),
    Arm("lowpass_c2_128", "lowpass", 128, 0.50),
    Arm("lowpass_c3_128", "lowpass", 128, 0.75),
    Arm("lowpass_c1_256", "lowpass", 256, 0.25),
    Arm("lowpass_c2_256", "lowpass", 256, 0.50),
    Arm("lowpass_c3_256", "lowpass", 256, 0.75),
    Arm("highpass_128", "highpass", 128, 0.50),
    Arm("highpass_256", "highpass", 256, 0.50),
    Arm("random_128", "random", 128, 0.50),
    Arm("random_256", "random", 256, 0.50),
    Arm("whitened_128", "whitened", 128),
    Arm("whitened_256", "whitened", 256),
)


def _commit() -> str:
    """EN: short commit. CN: 短 commit。"""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _field(count: int, grid: int, beta: float, seed: int) -> np.ndarray:
    """EN: Gaussian random field with radial power spectrum ~ (1+k^2)^(-beta/2), or white noise for beta=0. CN: 幂律谱随机场。"""
    rng = np.random.default_rng(seed_int("frequency-field", grid, beta, seed))
    white = rng.normal(size=(int(count), grid, grid)).astype(np.float64)
    if beta == 0.0:
        field = white
    else:
        freq = np.fft.fft2(white)
        kx = np.fft.fftfreq(grid)
        ky = np.fft.fftfreq(grid)
        radius = np.sqrt(kx[None, :] ** 2 + ky[:, None] ** 2)
        amplitude = (1.0 + (radius / (1.0 / grid)) ** 2) ** (-beta / 4.0)
        field = np.fft.ifft2(freq * amplitude[None, :, :]).real
    flat = field.reshape(int(count), -1)
    return flat.astype(np.float32)


_DATA_CACHE: dict[str, tuple[np.ndarray, np.ndarray, int, float]] = {}


def _make_data(name: str) -> tuple[np.ndarray, np.ndarray, int, float]:
    """EN: train/test data, grid side and beta. CN: 训练/测试数据、网格边长与 beta。"""
    if name in _DATA_CACHE:
        return _DATA_CACHE[name]
    if name == "power64":
        grid, beta = 8, 2.5
    elif name == "power256":
        grid, beta = 16, 2.5
    elif name == "white64":
        grid, beta = 8, 0.0
    else:
        raise ValueError(name)
    train = _field(8192, grid, beta, 10001)
    test = _field(2048, grid, beta, 20001)
    scale = float(train.std())
    result = (train / scale, test / scale, grid, beta)
    _DATA_CACHE[name] = result
    return result


def _sigma(grid: int, cutoff: float) -> np.ndarray:
    """EN: radial low/high-pass mask in 2-D FFT order. CN: 二维 FFT 的低/高通掩码。"""
    kx = np.fft.fftfreq(grid)
    radius = np.sqrt(kx[None, :] ** 2 + kx[:, None] ** 2)
    maximum = float(radius.max())
    return radius <= (cutoff * maximum) if cutoff > 0 else np.ones((grid, grid), dtype=bool)


def _transform_factory(arm: Arm, grid: int, train: np.ndarray, seed: int) -> Callable[[np.ndarray], np.ndarray]:
    """EN: the fixed linear map L for an arm. CN: 一个臂的固定线性映射 L。"""
    dimension = int(train.shape[1])
    if arm.kind in ("pixel", "independent"):
        return lambda x: x
    if arm.kind in ("lowpass", "highpass"):
        mask = _sigma(grid, arm.cutoff)
        if arm.kind == "highpass":
            mask = ~mask

        def filtered(x: np.ndarray) -> np.ndarray:
            shape = (len(x), grid, grid)
            freq = np.fft.fft2(x.reshape(shape))
            return np.fft.ifft2(freq * mask[None, :, :]).real.reshape(len(x), -1)

        return filtered
    if arm.kind == "whitened":
        std = train.std(axis=0).astype(np.float64)
        scale = 1.0 / np.maximum(std, 1e-8)
        return lambda x: x * scale[None, :]
    if arm.kind == "random":
        rank = int(_sigma(grid, arm.cutoff).sum())
        rng = np.random.default_rng(seed_int("frequency-random", grid, rank, seed))
        basis, _ = np.linalg.qr(rng.normal(size=(dimension, rank)))
        basis = basis[:, :rank].astype(np.float32)
        return lambda x: x @ basis
    raise ValueError(arm.kind)


def _cost_matrix(z: np.ndarray, x: np.ndarray) -> np.ndarray:
    """EN: squared Euclidean cost after the fixed linear map. CN: 固定线性映射后的平方欧氏代价。"""
    difference = z[:, None, :] - x[None, :, :]
    return (difference * difference).sum(-1).astype(np.float64)


def _exact_plan(cost: np.ndarray) -> np.ndarray:
    """EN: exact POT plan, uniform masses. CN: 均匀质量的精确 POT 计划。"""
    side = int(cost.shape[0])
    mass = np.full(side, 1.0 / side, dtype=np.float64)
    plan = np.asarray(ot.emd(mass, mass, cost, numItermax=2_000_000))
    if not np.isfinite(plan).all():
        raise FloatingPointError("POT plan is not finite")
    return plan


def _run_dir(name: str, arm: str, seed: int) -> Path:
    """EN: one run directory. CN: 单次运行目录。"""
    return OUT / "runs" / f"{name}_{arm}_s{seed}"


def _step(model: VelocityMLP, optimiser: torch.optim.Optimizer, z: torch.Tensor, x: torch.Tensor,
          t: torch.Tensor) -> None:
    """EN: one CFM update. CN: 一步 CFM。"""
    x_t = (1.0 - t) * z + t * x
    loss = ((model(x_t, t) - (x - z)) ** 2).mean()
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()


def _diagnostic_plan(arm: Arm, grid: int, train: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """EN: fixed diagnostic coupling, independent of the trained flow. CN: 与训练模型无关的固定诊断耦合。"""
    rng = np.random.default_rng(seed_int("frequency-diagnostic", grid, seed, arm.name))
    z_all = rng.normal(size=(POOL_MAX, train.shape[1])).astype(np.float32)
    x_all = train[rng.integers(0, len(train), size=POOL_MAX)].astype(np.float32)
    z = z_all[:arm.pool]
    x = x_all[:arm.pool]
    transform = _transform_factory(arm, grid, train, seed)
    if arm.kind == "independent":
        plan = np.full((arm.pool, arm.pool), 1.0 / (arm.pool * arm.pool), dtype=np.float32)
        columns = rng.integers(0, arm.pool, size=arm.pool)
    else:
        plan = _exact_plan(_cost_matrix(transform(z), transform(x))).astype(np.float32)
        columns = plan.argmax(1)
    return {"z": z, "x": x, "plan": plan, "columns": columns.astype(np.int64)}


def _d1_d2(plan: dict[str, np.ndarray], seed: int) -> tuple[float, float, float]:
    """EN: D1 conditional-velocity variance and D2 one-step landing W2^2; also raw transport cost. CN: D1/D2 与原始传输代价。"""
    z, x, coupling = plan["z"], plan["x"], plan["plan"]
    n = len(z)
    transport = float((coupling * _cost_matrix(z, x)).sum())
    # D2: E_pi[x|z] for every noise row.
    row_mass = coupling.sum(1, keepdims=True).clip(min=1e-12)
    landing = (coupling @ x) / row_mass
    mass_n = np.full(n, 1.0 / n)
    mass_m = np.full(len(x), 1.0 / len(x))
    d2 = float(ot.emd2(mass_n, mass_m, _cost_matrix(landing.astype(np.float64), x)))
    # D1: sample pairs from the full coupling, then estimate the conditional trace-cov of velocity by kNN.
    rng = np.random.default_rng(seed_int("frequency-d1", seed))
    probability = coupling.reshape(-1).astype(np.float64)
    probability /= probability.sum()
    count = 1024
    flat = rng.choice(probability.size, size=count, replace=True, p=probability)
    rows = flat // n
    cols = flat % n
    pair_z = z[rows]
    pair_x = x[cols]
    traces: list[float] = []
    k = min(16, count - 1)
    for t in np.linspace(0.1, 0.9, 9):
        x_t = (1.0 - t) * pair_z + t * pair_x
        velocity = pair_x - pair_z
        distance = ((x_t[:, None, :] - x_t[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(distance, np.inf)
        nearest = np.argpartition(distance, k, axis=1)[:, :k]
        local = velocity[nearest] - velocity[nearest].mean(1, keepdims=True)
        traces.append(float((local ** 2).sum(-1).mean()))
    return float(np.mean(traces)), d2, transport


def _sample(model: VelocityMLP, seed: int, device: str) -> tuple[dict[str, np.ndarray], dict[int, float]]:
    """EN: fixed-noise sample clouds and straightness at the NFE grid. CN: 固定噪声的 NFE 网格样本云与直线度。"""
    clouds = {}
    straightness = {}
    for nfe in NFE:
        points, ratio = _rollout(model, nfe=nfe, sampler="euler", device=device, seed=seed + 1, points=EVAL_POINTS)
        clouds[f"nfe{nfe}"] = points.astype(np.float32)
        straightness[nfe] = float(ratio)
    return clouds, straightness


def _exact_w2(first: np.ndarray, second: np.ndarray) -> float:
    """EN: exact W2 on 512 points. CN: 512 点的精确 W2。"""
    a = np.asarray(first[:512], dtype=np.float64)
    b = np.asarray(second[:512], dtype=np.float64)
    difference = a[:, None, :] - b[None, :, :]
    cost = np.einsum("bcd,bcd->bc", difference, difference)
    mass = np.full(len(a), 1.0 / len(a))
    return float(math.sqrt(ot.emd2(mass, mass, cost, numItermax=2_000_000)))


def run_one(name: str, arm: Arm, seed: int, device: str) -> bool:
    """EN: train/evaluate one arm; save plan, samples, metrics. CN: 训练/评估一个臂；保存计划、样本与指标。"""
    out_dir = _run_dir(name, arm.name, seed)
    if (out_dir / "done.json").exists():
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test, grid, beta = _make_data(name)
    transform = _transform_factory(arm, grid, train, seed)
    torch.manual_seed(seed_int("frequency-model", name, arm.name, seed))
    model = VelocityMLP(dim=int(train.shape[1]), hidden=HIDDEN).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    rng_noise = np.random.default_rng(seed_int("frequency-noise", name, seed))
    rng_data = np.random.default_rng(seed_int("frequency-data", name, seed))
    rng_time = np.random.default_rng(seed_int("frequency-time", name, seed))
    rng_pairs = np.random.default_rng(seed_int("frequency-pairs", name, arm.name, seed))
    started = time.perf_counter()
    for _ in range(STEPS):
        z_all = rng_noise.normal(size=(POOL_MAX, train.shape[1])).astype(np.float32)
        x_all = train[rng_data.integers(0, len(train), size=POOL_MAX)]
        t = torch.as_tensor(rng_time.random((BATCH, 1)), dtype=torch.float32, device=device)
        if arm.kind == "independent":
            z = torch.as_tensor(z_all[:BATCH], dtype=torch.float32, device=device)
            x = torch.as_tensor(x_all[:BATCH], dtype=torch.float32, device=device)
        else:
            z_np = z_all[:arm.pool]
            x_np = x_all[:arm.pool]
            cost = _cost_matrix(transform(z_np), transform(x_np))
            plan = _exact_plan(cost)
            if arm.pool == BATCH:
                rows = np.arange(BATCH)
            else:
                rows = rng_pairs.permutation(arm.pool)[:BATCH]
            columns = plan[rows].argmax(1)
            z = torch.as_tensor(z_np[rows], dtype=torch.float32, device=device)
            x = torch.as_tensor(x_np[columns], dtype=torch.float32, device=device)
        _step(model, optimiser, z, x, t)
    train_seconds = time.perf_counter() - started
    clouds, straightness = _sample(model, seed, device)
    fresh = test[:EVAL_POINTS]
    rows = []
    for nfe in NFE:
        sample = clouds[f"nfe{nfe}"]
        rows.append({"nfe": float(nfe), "exact_w2": _exact_w2(sample, fresh),
                     "sliced_w2": _sliced_w2(sample, fresh[:_sliced_points()], projections=256, seed=seed + 2),
                     "straightness": straightness[nfe]})
    plan = _diagnostic_plan(arm, grid, train, seed)
    d1, d2, transport = _d1_d2(plan, seed)
    metrics = {"d1": d1, "d2": d2, "transport_cost": transport, "train_seconds": train_seconds,
               "plan_entropy": float(-(plan["plan"] * np.log(np.clip(plan["plan"], 1e-12, None))).sum()
                                     / math.log(arm.pool ** 2)),
               "distinct_partners": float(len(np.unique(plan["columns"])) / arm.pool)}
    np.savez_compressed(out_dir / "plan.npz", **plan)
    np.savez_compressed(out_dir / "samples.npz", **clouds)
    records = [RunRecord(study="flow_matching_frequency_toy", geometry=name, arm=arm.name, k=int(train.shape[1]),
                         m=BATCH, draw=seed, metrics={**metrics, **row},
                         config={"stage": "E2_toy", "dataset": name, "grid": grid, "beta": beta, "arm": arm.name,
                                 "kind": arm.kind, "pool": arm.pool, "cutoff": arm.cutoff, "steps": STEPS,
                                 "batch": BATCH, "hidden": HIDDEN, "seed": seed, "nfe": int(nfe),
                                 "commit": _commit()}, extra={}) for row, nfe in zip(rows, NFE)]
    write_records(out_dir / "records.json", records,
                  provenance={"question": "does a fixed frequency-weighted W2 cost improve few-step flow matching?",
                              "stage": "E2 toy; instrumented for E3", "commit": _commit()})
    (out_dir / "done.json").write_text(json.dumps({"status": "ok", "metrics": metrics, "rows": rows,
                                                   "config": records[0].config}, indent=2) + "\n",
                                       encoding="utf-8")
    return True


def _sliced_points() -> int:
    """EN: sliced-W2 sample size. CN: 切片 W2 样本数。"""
    return 512


def _spearman(x: list[float], y: list[float]) -> float:
    """EN: Spearman rank correlation. CN: Spearman 秩相关。"""
    return float(spearmanr(x, y).statistic)


def analyse() -> int:
    """EN: E2 gate and E3 rank diagnostics. CN: E2 gate 与 E3 排序诊断。"""
    records = []
    for path in sorted((OUT / "runs").glob("*/done.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        print("no runs")
        return 0
    by: dict[tuple[str, str], dict[int, dict[str, object]]] = {}
    for payload in records:
        config = payload["config"]
        by.setdefault((str(config["dataset"]), str(config["arm"])), {})[int(config["seed"])] = payload
    lines = ["# E2 toy — frequency-weighted W2", "",
             "Synthetic Gaussian random fields; 5 seeds; 5,000 steps; MLP width 128; exact EMD pool 128/256.",
             "The low/high/random/whitened costs are fixed linear maps; exact W2 is the quality metric at NFE 4.",
             "", "## E2 gate at NFE 4", "",
             "A low-pass arm is a win when it improves exact W2 over the same-pool pixel W2 by more than "
             "max(2 SEM, 5% of the pixel value) in at least 4/5 seeds.", "",
             "| instance | arm | pool | exact W2 | vs pixel | threshold | wins |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lowpass_wins: dict[str, list[int]] = {name: [] for name in INSTANCES}
    for name in INSTANCES:
        pixels = {pool: by.get((name, f"pixel_w2_{pool}"), {}) for pool in (128, 256)}
        for arm in ARMS:
            if arm.kind not in ("lowpass", "highpass", "random", "whitened", "pixel"):
                continue
            data = by.get((name, arm.name), {})
            if len(data) < 5:
                continue
            values = [float(next(row for row in data[seed]["rows"] if int(row["nfe"]) == 4)["exact_w2"]) for seed in range(5)]
            baseline = pixels[arm.pool]
            if len(baseline) < 5:
                continue
            base = [float(next(row for row in baseline[seed]["rows"] if int(row["nfe"]) == 4)["exact_w2"]) for seed in range(5)]
            difference = np.asarray(base) - np.asarray(values)
            sem = difference.std(ddof=1) / math.sqrt(5)
            threshold = max(2 * sem, 0.05 * float(np.mean(base)))
            wins = int((difference > threshold).sum())
            if arm.kind == "lowpass":
                lowpass_wins[name].append(wins)
            lines.append(f"| {name} | {arm.name} | {arm.pool} | {np.mean(values):.4f} | {difference.mean():+.4f} | "
                         f"{threshold:.4f} | {wins}/5 |")
    structured = any(wins >= 4 for name in ("power64", "power256") for wins in lowpass_wins[name])
    negative = any(wins >= 4 for wins in lowpass_wins["white64"])
    lines += ["", f"**E2 outcome:** structured low-pass win = {structured}; negative low-pass win = {negative}. "
              f"Gate {'PASS' if structured and not negative else 'FAIL'}.", "",
              "## E3 rank diagnostics", "",
              "| instance | diagnostic | Spearman vs exact W2 NFE4 |", "| --- | --- | ---: |"]
    e3: dict[str, dict[str, float]] = {}
    for name in INSTANCES:
        arms = [arm for arm in ARMS if len(by.get((name, arm.name), {})) >= 5]
        quality = [np.mean([float(next(row for row in by[(name, arm.name)][seed]["rows"] if int(row["nfe"]) == 4)["exact_w2"])
                            for seed in range(5)]) for arm in arms]
        e3[name] = {}
        for key in ("d1", "d2", "transport_cost"):
            values = [np.mean([float(by[(name, arm.name)][seed]["metrics"][key]) for seed in range(5)]) for arm in arms]
            e3[name][key] = _spearman(values, quality)
            lines.append(f"| {name} | {key} | {e3[name][key]:+.3f} |")
    beats = []
    for name in ("power64", "power256"):
        base = abs(e3[name]["transport_cost"])
        for key in ("d1", "d2"):
            if abs(e3[name][key]) > base + 0.10:
                beats.append(f"{name}:{key}")
    lines += ["", f"**E3 outcome:** diagnostics beating transport by >0.10 in |Spearman|: "
              f"{', '.join(beats) if beats else 'none'}.", ""]
    (OUT / "E2_E3_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _ = (structured, negative)
    print(f"wrote {OUT / 'E2_E3_REPORT.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="E2 frequency toy")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--analyse", action="store_true")
    parser.add_argument("--instances", nargs="+", default=list(INSTANCES))
    parser.add_argument("--arms", nargs="+", default=[arm.name for arm in ARMS])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args(argv)
    if args.analyse:
        return analyse()
    if not args.run:
        parser.error("choose --run or --analyse")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    selected = [arm for arm in ARMS if arm.name in set(args.arms)]
    for name in args.instances:
        for arm in selected:
            for seed in args.seeds:
                run_one(name, arm, int(seed), device)
    return analyse()


if __name__ == "__main__":
    raise SystemExit(main())
