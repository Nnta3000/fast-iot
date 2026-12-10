"""
EN: **Level 0 headroom gate: three 2-D targets, two MLP widths, four pre-registered couplings.**

    The protocol is frozen in `LEVEL0_PROTOCOL.md`. This module only implements the gate:
    `independent`, exact `w2` (pool = batch), `w2_pool` (1024-point Sinkhorn plan reused for four
    256-point steps, rows once) and the `reflow` reference. No MAC or learned-cost arm is trained
    here; those start only after an instance passes the gate.

    Every completed `(target, width, seed, arm)` run writes its own records and `done.json`.
    Training additionally writes a resumable `state.pt` every `SAVE_EVERY` steps, so a killed
    process loses at most one save interval of work. Re-running the same command skips completed
    runs and resumes unfinished ones.

CN: **Level 0 headroom gate：三个二维目标、两个 MLP 宽度、四个预注册耦合。** 协议冻结在
    `LEVEL0_PROTOCOL.md`；本模块只实现 gate，不训练 MAC 或 learned cost。每个完成的
    `(target, width, seed, arm)` 单独写 records 与 done.json；训练每 `SAVE_EVERY` 步写可恢复的
    state.pt，进程被杀最多丢一个保存间隔。重复运行会跳过已完成项并从 state.pt 恢复未完成项。

    python -m experiments.studies.flow_matching.headroom.level0_gate --smoke
    python -m experiments.studies.flow_matching.headroom.level0_gate --run
    python -m experiments.studies.flow_matching.headroom.level0_gate --analyse
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import ot
import torch

from experiments.records import RunRecord, write_records
from experiments.studies.flow_matching.coupling.run import EVAL_POINTS, VelocityMLP, _rollout, _sliced_w2
from experiments.studies.flow_matching.coupling.seeds import seed_int
from experiments.studies.flow_matching.headroom.cifar import _sinkhorn_log
from experiments.studies.flow_matching.headroom.common import EMA, teacher_bank

TARGETS = ("checkerboard4", "gaussians25", "pinwheel5")
WIDTHS = (16, 64)
SEEDS = (0, 1, 2, 3, 4)
GATE_ARMS = ("independent", "w2", "w2_pool", "reflow")
STEPS = 10_000
BATCH = 256
POOL = 1024
BLOCK = POOL // BATCH
TRAIN_POINTS = 8192
NFE_GRID = (1, 2, 4, 8)
SAVE_EVERY = 1000
EMA_DECAY = 0.999
OUT = Path("experiments/out/flow_matching_headroom/level0_gate")


def _commit() -> str:
    """EN: short commit of this tree. CN: 本工作树的短 commit。"""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - the provenance string must never fail a run
        return "unknown"


# ---------------------------------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------------------------------

def _checkerboard4(count: int, rng: np.random.Generator) -> np.ndarray:
    """EN: uniform on the eight black unit squares of the 4x4 board in [-2, 2]^2. CN: [-2,2]^2 上 4x4 棋盘八个黑格内均匀。"""
    cells = np.asarray([(i, j) for i in range(4) for j in range(4) if (i + j) % 2 == 0], dtype=np.float64)
    chosen = cells[rng.integers(0, len(cells), size=int(count))]
    return (-2.0 + chosen + rng.random((int(count), 2))).astype(np.float64)


def _gaussians25(count: int, rng: np.random.Generator) -> np.ndarray:
    """EN: 5x5 equal-weight isotropic Gaussians, sigma 0.05, centres on {-2,-1,0,1,2}^2. CN: 5x5 等权各向同性高斯，sigma 0.05。"""
    centres = np.asarray([(x, y) for x in np.linspace(-2.0, 2.0, 5) for y in np.linspace(-2.0, 2.0, 5)])
    chosen = centres[rng.integers(0, len(centres), size=int(count))]
    return (chosen + 0.05 * rng.normal(size=(int(count), 2))).astype(np.float64)


def _pinwheel5(count: int, rng: np.random.Generator) -> np.ndarray:
    """EN: five equal-weight elongated Gaussians at angles 2*pi*k/5, radius 1.25, sigma_par 0.5, sigma_perp 0.05. CN: 五臂风车。"""
    arms = rng.integers(0, 5, size=int(count))
    angles = 2.0 * np.pi * arms / 5.0
    along = 1.25 + 0.5 * rng.normal(size=int(count))
    across = 0.05 * rng.normal(size=int(count))
    x = along * np.cos(angles) - across * np.sin(angles)
    y = along * np.sin(angles) + across * np.cos(angles)
    return np.stack([x, y], axis=1).astype(np.float64)


_GENERATORS: dict[str, Callable[[int, np.random.Generator], np.ndarray]] = {
    "checkerboard4": _checkerboard4,
    "gaussians25": _gaussians25,
    "pinwheel5": _pinwheel5,
}


def target(name: str, count: int, seed: int) -> np.ndarray:
    """EN: draw a fixed target sample. CN: 抽固定目标样本。"""
    if name not in _GENERATORS:
        raise ValueError(f"unknown target: {name!r}")
    rng = np.random.default_rng(seed_int(name, "level0-target", int(seed)))
    return _GENERATORS[name](int(count), rng)


# ---------------------------------------------------------------------------------------------------
# Paired streams: one 1024-point block per four 256-point steps, shared by every arm
# ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Streams:
    """EN: paired noise/data/time blocks; all arms at one (target, seed) see the same blocks. CN: 配对 block；同一 (target,seed) 的各臂共享。"""
    noise: np.ndarray   # [blocks, POOL, 2], float32
    data: np.ndarray    # [blocks, POOL], int64
    time: np.ndarray    # [blocks, POOL, 1], float32


def make_streams(name: str, seed: int) -> Streams:
    """EN: deterministic blocks, independent of width so the two capacities see the same stream. CN: 与 width 无关的确定 block。"""
    blocks = STEPS // BLOCK
    noise_rng = np.random.default_rng(seed_int(name, "level0-noise", int(seed)))
    data_rng = np.random.default_rng(seed_int(name, "level0-data-stream", int(seed)))
    time_rng = np.random.default_rng(seed_int(name, "level0-time", int(seed)))
    noise = noise_rng.normal(size=(blocks, POOL, 2)).astype(np.float32)
    data = np.empty((blocks, POOL), dtype=np.int64)
    for block in range(blocks):
        data[block] = data_rng.choice(TRAIN_POINTS, size=POOL, replace=False)
    times = time_rng.random((blocks, POOL, 1)).astype(np.float32)
    return Streams(noise=noise, data=data, time=times)


def _step_batch(streams: Streams, data: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EN: the 256-point batch at `step`. CN: 第 step 步的 256 点批次。"""
    block = step // BLOCK
    offset = (step % BLOCK) * BATCH
    x0 = streams.noise[block, offset:offset + BATCH]
    x1 = data[streams.data[block, offset:offset + BATCH]]
    t = streams.time[block, offset:offset + BATCH]
    return x0, x1, t


# ---------------------------------------------------------------------------------------------------
# Atomic persistence
# ---------------------------------------------------------------------------------------------------

def _atomic_json(path: Path, payload: object) -> None:
    """EN: write JSON via a temporary file and rename. CN: 临时文件写入后原子重命名。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_torch(path: Path, payload: object) -> None:
    """EN: write a torch payload via a temporary file and rename. CN: torch 载荷原子写入。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


_STREAM_CACHE: dict[tuple[str, int], Streams] = {}
_DATA_CACHE: dict[str, np.ndarray] = {}


def _streams_for(name: str, seed: int) -> Streams:
    """EN: cache the paired stream per (target, seed); width must not change it. CN: 按 (target,seed) 缓存，width 不改变它。"""
    key = (name, int(seed))
    if key not in _STREAM_CACHE:
        _STREAM_CACHE[key] = make_streams(name, int(seed))
    return _STREAM_CACHE[key]


def _data_for(name: str) -> np.ndarray:
    """EN: cache the 8192-point training set. CN: 缓存 8192 点训练集。"""
    if name not in _DATA_CACHE:
        _DATA_CACHE[name] = target(name, TRAIN_POINTS, 10001)
    return _DATA_CACHE[name]


def _run_dir(name: str, width: int, seed: int, arm: str) -> Path:
    """EN: one directory per run, which is also the resume unit. CN: 每次运行一个目录，也是恢复单元。"""
    return OUT / "runs" / f"{name}_w{width}_s{seed}_{arm}"


def _config(name: str, width: int, seed: int, arm: str) -> dict[str, object]:
    """EN: frozen config written into every row. CN: 写入每行的冻结配置。"""
    return {"stage": "level0_gate", "dataset": name, "arm": arm, "seed": seed, "width": width,
            "steps": STEPS, "batch": BATCH, "pool": POOL if arm == "w2_pool" else BATCH,
            "pool_block": BLOCK, "ema": EMA_DECAY, "lr": 1e-3, "optimiser": "adam",
            "sampler": "euler", "nfe": 0, "device": "cuda" if torch.cuda.is_available() else "cpu",
            "commit": _commit()}


# ---------------------------------------------------------------------------------------------------
# Coupling implementations
# ---------------------------------------------------------------------------------------------------

class _Independent:
    """EN: random pairs already in the shared batch. CN: 共享批次内的随机配对。"""

    def __call__(self, step: int, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x0, x1

    def state(self) -> dict[str, object]:
        return {}

    def load(self, state: dict[str, object]) -> None:
        del state


class _W2:
    """EN: exact OT inside the 256-point batch; no random state. CN: 256 点批内精确 OT，无随机状态。"""

    def __init__(self) -> None:
        self.plan_seconds = 0.0

    def __call__(self, step: int, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        started = time.perf_counter()
        x0_np = x0.detach().cpu().numpy().astype(np.float64)
        x1_np = x1.detach().cpu().numpy().astype(np.float64)
        cost = ((x0_np[:, None, :] - x1_np[None, :, :]) ** 2).sum(-1)
        mass = np.full(len(x0_np), 1.0 / len(x0_np), dtype=np.float64)
        plan = np.asarray(ot.emd(mass, mass, cost, numItermax=2_000_000))
        columns = plan.argmax(axis=1)
        if np.unique(columns).size != len(columns):
            raise RuntimeError("exact OT did not return a permutation")
        self.plan_seconds += time.perf_counter() - started
        return x0, x1[torch.as_tensor(columns, dtype=torch.long, device=x1.device)]

    def state(self) -> dict[str, object]:
        return {"plan_seconds": self.plan_seconds}

    def load(self, state: dict[str, object]) -> None:
        self.plan_seconds = float(state.get("plan_seconds", 0.0))


class _W2Pool:
    """EN: 1024x1024 scale-free Sinkhorn plan, sampled one column per row, reused for four steps. CN: 1024 Sinkhorn 计划，每行采一列，复用四步。"""

    def __init__(self, name: str, seed: int, streams: Streams, data: np.ndarray, device: str) -> None:
        self.name = name
        self.streams = streams
        self.data = data
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed_int(name, "level0-w2pool", seed))
        self.plan_block = -1
        self.columns: torch.Tensor | None = None
        self.pool_x0: torch.Tensor | None = None
        self.pool_x1: torch.Tensor | None = None
        self.plan_seconds = 0.0
        self.plans = 0
        self.distinct: list[float] = []

    def _plan(self, block: int) -> None:
        """EN: make the plan for one block and cache its sampled columns. CN: 为一个 block 建计划并缓存采样列。"""
        started = time.perf_counter()
        self.pool_x0 = torch.as_tensor(self.streams.noise[block], dtype=torch.float32, device=self.device)
        self.pool_x1 = torch.as_tensor(self.data[self.streams.data[block]], dtype=torch.float32, device=self.device)
        cost = ((self.pool_x0[:, None, :] - self.pool_x1[None, :, :]) ** 2).sum(-1)
        plan, _, _ = _sinkhorn_log(cost, 0.1, 300)
        self.columns = torch.multinomial(plan.float(), 1, generator=self.generator).squeeze(1)
        self.plan_block = int(block)
        self.plan_seconds += time.perf_counter() - started
        self.plans += 1
        self.distinct.append(float(torch.unique(self.columns).numel()) / float(POOL))

    def __call__(self, step: int, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del x0, x1
        block = step // BLOCK
        if self.plan_block != block:
            self._plan(block)
        if self.pool_x0 is None or self.pool_x1 is None:
            # Resumed in the middle of a block: keep the saved columns, rebuild only the pools.
            self.pool_x0 = torch.as_tensor(self.streams.noise[block], dtype=torch.float32, device=self.device)
            self.pool_x1 = torch.as_tensor(self.data[self.streams.data[block]], dtype=torch.float32, device=self.device)
        assert self.columns is not None and self.pool_x0 is not None and self.pool_x1 is not None
        offset = (step % BLOCK) * BATCH
        rows = torch.arange(offset, offset + BATCH, device=self.device)
        return self.pool_x0[rows], self.pool_x1[self.columns[rows]]

    def state(self) -> dict[str, object]:
        return {"plan_block": self.plan_block,
                "columns": self.columns.detach().cpu() if self.columns is not None else None,
                "generator": self.generator.get_state().cpu(),
                "plan_seconds": self.plan_seconds, "plans": self.plans,
                "distinct": list(self.distinct)}

    def load(self, state: dict[str, object]) -> None:
        self.plan_block = int(state.get("plan_block", -1))
        columns = state.get("columns")
        self.columns = columns.to(self.device) if isinstance(columns, torch.Tensor) else None
        generator = state.get("generator")
        if isinstance(generator, torch.Tensor):
            self.generator.set_state(generator.to(self.device))
        self.plan_seconds = float(state.get("plan_seconds", 0.0))
        self.plans = int(state.get("plans", 0))
        self.distinct = [float(value) for value in state.get("distinct", [])]  # type: ignore[union-attr]


class _ReflowStudent:
    """EN: CFM on fixed (noise, teacher endpoint) bank pairs. CN: 固定 (noise, teacher endpoint) bank 上的 CFM。"""

    def __init__(self, name: str, width: int, noise: np.ndarray, endpoints: np.ndarray, seed: int,
                 device: str) -> None:
        self.noise = noise
        self.endpoints = endpoints
        self.device = device
        self.rng = np.random.default_rng(seed_int(name, "level0-reflow-pairs", int(width), int(seed)))

    def __call__(self, step: int, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del x0, x1
        index = self.rng.choice(len(self.noise), size=BATCH, replace=False)
        x0 = torch.as_tensor(self.noise[index], dtype=torch.float32, device=self.device)
        x1 = torch.as_tensor(self.endpoints[index], dtype=torch.float32, device=self.device)
        return x0, x1

    def state(self) -> dict[str, object]:
        return {"rng": self.rng.bit_generator.state}

    def load(self, state: dict[str, object]) -> None:
        if "rng" in state:
            self.rng.bit_generator.state = state["rng"]


# ---------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------

def _cfm_step(model: VelocityMLP, optimiser: torch.optim.Optimizer, x0: torch.Tensor, x1: torch.Tensor,
              t: torch.Tensor) -> None:
    """EN: one CFM update. CN: 一步 CFM。"""
    x_t = (1.0 - t) * x0 + t * x1
    loss = ((model(x_t, t) - (x1 - x0)) ** 2).mean()
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()


def _initial_state(target_name: str, width: int, seed: int, key: str) -> dict[str, object]:
    """EN: deterministic model initialisation shared by arms. CN: 各臂共享的确定初始化。"""
    torch.manual_seed(seed_int(target_name, key, int(width), int(seed)))
    model = VelocityMLP(dim=2, hidden=int(width))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    ema = EMA(model, decay=EMA_DECAY)
    return {"model": model, "optimiser": optimiser, "ema": ema}


def _save_train_state(path: Path, *, phase: str, step: int, state: dict[str, object], coupler: object,
                      stats: dict[str, float], name: str, width: int, seed: int, arm: str) -> None:
    """EN: atomic state for a killed process. CN: 进程被杀时的原子状态。"""
    payload = {"phase": phase, "step": int(step), "target": name, "width": int(width), "seed": int(seed),
               "arm": arm, "config": _config(name, width, seed, arm),
               "model": state["model"].state_dict(), "optimiser": state["optimiser"].state_dict(),
               "ema": state["ema"].model.state_dict(), "coupler": coupler.state(), "stats": stats}
    _atomic_torch(path, payload)


def _load_train_state(path: Path, state: dict[str, object], coupler: object) -> tuple[str, int, dict[str, float]]:
    """EN: restore model/optimiser/EMA/coupler. CN: 恢复模型、优化器、EMA、耦合状态。"""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state["model"].load_state_dict(payload["model"])
    state["optimiser"].load_state_dict(payload["optimiser"])
    state["ema"].model.load_state_dict(payload["ema"])
    coupler.load(payload["coupler"])
    return str(payload["phase"]), int(payload["step"]), dict(payload["stats"])


def _optimizer_to(optimiser: torch.optim.Optimizer, device: str) -> None:
    """EN: resumed Adam state arrives on CPU; move every tensor to the parameter device. CN: 恢复的 Adam 状态在 CPU，移到参数设备。"""
    for state in optimiser.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _train_flow(*, name: str, width: int, seed: int, arm: str, streams: Streams, data: np.ndarray,
                device: str, coupler: object, state: dict[str, object], out_dir: Path,
                start_step: int = 0, stats: dict[str, float] | None = None, phase: str = "train",
                save_path: Path | None = None,
                save_cb: Callable[[int, dict[str, object], dict[str, float]], None] | None = None
                ) -> tuple[dict[str, object], dict[str, float]]:
    """EN: the shared CFM loop with periodic atomic state saves. CN: 共用 CFM 循环，定期原子保存。"""
    model = state["model"]
    optimiser = state["optimiser"]
    ema = state["ema"]
    model.to(device)
    ema.model.to(device)
    _optimizer_to(optimiser, device)
    stats = dict(stats or {})
    for key in ("train_seconds", "coupling_seconds", "plan_seconds", "plans", "distinct", "teacher_seconds",
                "bank_seconds", "extra_forward_evals"):
        stats.setdefault(key, 0.0 if key not in ("distinct",) else 0.0)
    started = time.perf_counter()
    for step in range(int(start_step), STEPS):
        x0_np, x1_np, t_np = _step_batch(streams, data, step)
        x0 = torch.as_tensor(x0_np, dtype=torch.float32, device=device)
        x1 = torch.as_tensor(x1_np, dtype=torch.float32, device=device)
        t = torch.as_tensor(t_np, dtype=torch.float32, device=device)
        coupling_started = time.perf_counter()
        x0, x1 = coupler(step, x0, x1)  # type: ignore[operator]
        stats["coupling_seconds"] += time.perf_counter() - coupling_started
        _cfm_step(model, optimiser, x0, x1, t)
        ema.update(model)
        if (step + 1) % SAVE_EVERY == 0 or (step + 1) == STEPS:
            stats["train_seconds"] += time.perf_counter() - started
            started = time.perf_counter()
            if save_cb is not None:
                save_cb(step + 1, state, stats)
            else:
                _save_train_state(save_path or (out_dir / "state.pt"), phase=phase, step=step + 1, state=state,
                                  coupler=coupler, stats=stats, name=name, width=width, seed=seed, arm=arm)
    stats["train_seconds"] += time.perf_counter() - started
    return state, stats


def _eval_model(model: VelocityMLP, name: str, seed: int, device: str) -> tuple[list[dict[str, float]], float]:
    """EN: sliced W2 at NFE 1/2/4/8 plus straightness, and the target floor. CN: NFE 1/2/4/8 切片 W2、直线度与 floor。"""
    fresh = target(name, EVAL_POINTS, 30001 + int(seed))
    floor = _floor(name)
    model.to(device)
    model.eval()
    rows: list[dict[str, float]] = []
    for nfe in NFE_GRID:
        samples, straightness = _rollout(model, nfe=int(nfe), sampler="euler", device=device, seed=int(seed) + 1)
        value = _sliced_w2(samples, fresh, projections=512, seed=int(seed) + 2)
        rows.append({"sw2": float(value), "floor_sw2": float(floor), "straightness": float(straightness),
                     "nfe": float(nfe)})
    return rows, float(floor)


_FLOOR_CACHE: dict[str, float] = {}


def _floor(name: str) -> float:
    """EN: two fresh real samples at the evaluation size. CN: 两个新的真实样本的 floor。"""
    if name not in _FLOOR_CACHE:
        first = target(name, EVAL_POINTS, 40001)
        second = target(name, EVAL_POINTS, 40002)
        _FLOOR_CACHE[name] = _sliced_w2(first, second, projections=512, seed=1)
    return _FLOOR_CACHE[name]


def _write_run_records(out_dir: Path, name: str, width: int, seed: int, arm: str, rows: list[dict[str, float]],
                       metrics: dict[str, float]) -> None:
    """EN: write one run's records atomically enough for resume (done.json is the commit marker). CN: 写单次运行 records。"""
    records = [RunRecord(study="flow_matching_headroom_level0", geometry=name, arm=arm, k=2, m=BATCH,
                         draw=int(seed), metrics={**row, **metrics, "width": float(width)},
                         config={**_config(name, width, seed, arm), "nfe": int(row["nfe"])},
                         extra={}) for row in rows]
    write_records(out_dir / "records.json", records,
                  provenance={"question": "Level 0 headroom gate: is there coupling headroom at NFE 2?",
                              "protocol": "LEVEL0_PROTOCOL.md", "target": name, "width": width, "seed": seed,
                              "arm": arm, "steps": STEPS, "batch": BATCH, "commit": _commit(),
                              "note": "reflow is a reference; w2_pool samples one column per row; rows are used once"})


# ---------------------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------------------

def _done_payload(name: str, width: int, seed: int, arm: str, rows: list[dict[str, float]],
                  metrics: dict[str, float]) -> dict[str, object]:
    """EN: compact commit marker read by the gate analysis. CN: gate 分析读取的提交标记。"""
    return {"status": "ok", "config": _config(name, width, seed, arm),
            "rows": rows, "metrics": metrics, "finished": time.time()}


def run_one(name: str, width: int, seed: int, arm: str, device: str, log_path: Path) -> bool:
    """EN: train/evaluate one gate run, resuming from state.pt if present. CN: 训练/评估一次 gate 运行，可从 state.pt 恢复。"""
    out_dir = _run_dir(name, width, seed, arm)
    done_path = out_dir / "done.json"
    if done_path.exists():
        _append_log(log_path, f"skip {name} w{width} s{seed} {arm}: done")
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    streams = _streams_for(name, seed)
    data = _data_for(name)
    state_path = out_dir / "state.pt"
    _append_log(log_path, f"start {name} w{width} s{seed} {arm}")

    if arm == "reflow":
        _run_reflow(name, width, seed, streams, data, device, out_dir, state_path, log_path)
    else:
        _run_plain(name, width, seed, arm, streams, data, device, out_dir, state_path, log_path)

    # The state is final; evaluate only once, then mark done.
    rows, floor = _eval_model(state_model(out_dir, name, width, seed, arm), name, seed, device)
    metrics = {**_final_stats(out_dir, arm), "floor_sw2": floor, "width": float(width)}
    _write_run_records(out_dir, name, width, seed, arm, rows, metrics)
    _atomic_json(done_path, _done_payload(name, width, seed, arm, rows, metrics))
    _append_log(log_path, f"done {name} w{width} s{seed} {arm}: " +
                " ".join(f"NFE{int(row['nfe'])}={row['sw2']:.3f}" for row in rows))
    return True


def _append_log(path: Path, message: str) -> None:
    """EN: append a timestamped line and flush. CN: 追加带时间戳的一行并 flush。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H:%M:%S")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {message}\n")
        handle.flush()
    print(f"[{stamp}] {message}", flush=True)


def state_model(out_dir: Path, name: str, width: int, seed: int, arm: str) -> VelocityMLP:
    """EN: rebuild the evaluation model from the final state. CN: 从最终 state 重建评估模型。"""
    del name, seed, arm
    payload = torch.load(out_dir / "state.pt", map_location="cpu", weights_only=False)
    model = VelocityMLP(dim=2, hidden=int(width))
    model.load_state_dict(payload["ema"])
    return model


def _final_stats(out_dir: Path, arm: str) -> dict[str, float]:
    """EN: compute timings from the final state, not from NaN placeholders. CN: 从最终 state 读取计算量。"""
    if arm == "reflow":
        payload = torch.load(out_dir / "student.pt", map_location="cpu", weights_only=False)
        stats = {key: float(value) for key, value in payload["stats"].items()}
        teacher = torch.load(out_dir / "teacher.pt", map_location="cpu", weights_only=False)
        stats["teacher_seconds"] = float(teacher.get("train_seconds", stats.get("teacher_seconds", 0.0)))
        return stats
    payload = torch.load(out_dir / "state.pt", map_location="cpu", weights_only=False)
    return {key: float(value) for key, value in payload.get("stats", {}).items()}


def _run_plain(name: str, width: int, seed: int, arm: str, streams: Streams, data: np.ndarray, device: str,
               out_dir: Path, state_path: Path, log_path: Path) -> None:
    """EN: independent/w2/w2_pool training with resume. CN: independent/w2/w2_pool 训练与恢复。"""
    if arm == "independent":
        coupler: object = _Independent()
    elif arm == "w2":
        coupler = _W2()
    elif arm == "w2_pool":
        coupler = _W2Pool(name, seed, streams, data, device)
    else:
        raise ValueError(arm)
    state = _initial_state(name, width, seed, "level0-model")
    start = 0
    stats: dict[str, float] = {}
    if state_path.exists():
        phase, start, stats = _load_train_state(state_path, state, coupler)
        _append_log(log_path, f"resume {name} w{width} s{seed} {arm} at step {start} ({phase})")
    stats = _train_flow(name=name, width=width, seed=seed, arm=arm, streams=streams, data=data, device=device,
                        coupler=coupler, state=state, out_dir=out_dir, start_step=start, stats=stats)[1]
    stats["plan_seconds"] = float(getattr(coupler, "plan_seconds", 0.0))
    stats["plans"] = float(getattr(coupler, "plans", 0.0))
    stats["distinct"] = float(np.mean(coupler.distinct)) if getattr(coupler, "distinct", []) else 0.0
    stats["extra_forward_evals"] = 0.0
    _save_train_state(state_path, phase="done", step=STEPS, state=state, coupler=coupler, stats=stats,
                      name=name, width=width, seed=seed, arm=arm)


def _run_reflow(name: str, width: int, seed: int, streams: Streams, data: np.ndarray, device: str,
                out_dir: Path, state_path: Path, log_path: Path) -> None:
    """EN: teacher (independent), bank, then student on bank pairs; each phase resumable. CN: teacher、bank、student，各阶段可恢复。"""
    del state_path
    teacher_path = out_dir / "teacher.pt"
    teacher_state_path = out_dir / "teacher_state.pt"
    bank_path = out_dir / "bank.pt"
    student_path = out_dir / "student.pt"
    teacher_state = _initial_state(name, width, seed, "level0-model")
    student_state = _initial_state(name, width, seed, "level0-reflow-student")
    stats: dict[str, float] = {"train_seconds": 0.0, "coupling_seconds": 0.0, "plan_seconds": 0.0,
                               "plans": 0.0, "distinct": 0.0, "teacher_seconds": 0.0, "bank_seconds": 0.0,
                               "extra_forward_evals": 0.0}

    if not teacher_path.exists():
        ind = _Independent()
        teacher_start = 0
        teacher_stats: dict[str, float] = {}
        if teacher_state_path.exists():
            phase, teacher_start, teacher_stats = _load_train_state(teacher_state_path, teacher_state, ind)
            _append_log(log_path, f"resume reflow teacher {name} w{width} s{seed} at {teacher_start} ({phase})")
        _, teacher_stats = _train_flow(name=name, width=width, seed=seed, arm="reflow_teacher", streams=streams,
                                       data=data, device=device, coupler=ind, state=teacher_state, out_dir=out_dir,
                                       start_step=teacher_start, stats=teacher_stats, phase="teacher",
                                       save_path=teacher_state_path)
        stats["teacher_seconds"] = float(teacher_stats.get("train_seconds", 0.0))
        _atomic_torch(teacher_path, {"ema": teacher_state["ema"].model.state_dict(),
                                     "model": teacher_state["model"].state_dict(),
                                     "train_seconds": stats["teacher_seconds"]})
        _append_log(log_path, f"reflow teacher {name} w{width} s{seed}: {stats['teacher_seconds']:.1f}s")
    else:
        saved_teacher = torch.load(teacher_path, map_location="cpu", weights_only=False)
        stats["teacher_seconds"] = float(saved_teacher.get("train_seconds", 0.0))

    if not bank_path.exists():
        started = time.perf_counter()
        saved = torch.load(teacher_path, map_location=device, weights_only=False)
        teacher = VelocityMLP(dim=2, hidden=int(width)).to(device)
        teacher.load_state_dict(saved["ema"])
        noise, endpoints, _ = teacher_bank(teacher, size=10 * len(data), steps=20,
                                           seed=seed_int(name, "level0-bank", width, seed), device=device)
        stats["bank_seconds"] = time.perf_counter() - started
        _atomic_torch(bank_path, {"noise": noise, "endpoints": endpoints, "seconds": stats["bank_seconds"]})
        _append_log(log_path, f"reflow bank {name} w{width} s{seed}: {stats['bank_seconds']:.1f}s")
    bank = torch.load(bank_path, map_location="cpu", weights_only=False)
    stats["bank_seconds"] = float(bank.get("seconds", stats["bank_seconds"]))
    noise = np.asarray(bank["noise"], dtype=np.float32)
    endpoints = np.asarray(bank["endpoints"], dtype=np.float32)
    student = _ReflowStudent(name, width, noise, endpoints, seed, device)
    if student_path.exists():
        saved = torch.load(student_path, map_location="cpu", weights_only=False)
        student_state["model"].load_state_dict(saved["model"])
        student_state["optimiser"].load_state_dict(saved["optimiser"])
        student_state["ema"].model.load_state_dict(saved["ema"])
        student.load(saved["coupler"])
        start = int(saved["step"])
        stats.update({key: float(value) for key, value in saved["stats"].items()})
        _append_log(log_path, f"resume reflow student {name} w{width} s{seed} at {start}")
    else:
        start = 0
    stats = _train_flow(name=name, width=width, seed=seed, arm="reflow", streams=streams, data=data, device=device,
                        coupler=student, state=student_state, out_dir=out_dir, start_step=start, stats=stats,
                        phase="student",
                        save_cb=lambda step, state, stats_: _atomic_torch(
                            student_path, {"step": step, "model": state["model"].state_dict(),
                                           "optimiser": state["optimiser"].state_dict(),
                                           "ema": state["ema"].model.state_dict(),
                                           "coupler": student.state(), "stats": stats_}))[1]
    _atomic_torch(student_path, {"step": STEPS, "model": student_state["model"].state_dict(),
                                 "optimiser": student_state["optimiser"].state_dict(),
                                 "ema": student_state["ema"].model.state_dict(), "coupler": student.state(),
                                 "stats": stats})
    # The final evaluation model is the student EMA.
    _atomic_torch(out_dir / "state.pt", {"ema": student_state["ema"].model.state_dict(),
                                         "model": student_state["model"].state_dict(), "stats": stats})


# ---------------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------------

def _load_done() -> list[dict[str, object]]:
    """EN: every completed gate run. CN: 所有完成的 gate 运行。"""
    rows: list[dict[str, object]] = []
    for path in sorted((OUT / "runs").glob("*/done.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def _paired(values_a: list[float], values_b: list[float]) -> dict[str, float]:
    """EN: paired difference a-b, SEM and fraction below zero. CN: 配对差、SEM 与小于零比例。"""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    difference = a - b
    sem = float(difference.std(ddof=1) / math.sqrt(len(difference))) if len(difference) > 1 else float("nan")
    return {"mean": float(difference.mean()), "sd": float(difference.std(ddof=1)) if len(difference) > 1 else 0.0,
            "sem": sem, "better": int((difference < 0).sum()), "n": int(len(difference))}


def analyse() -> int:
    """EN: gate table and pre-registered verdict. CN: gate 表与预注册判据。"""
    done = _load_done()
    if not done:
        print("no completed runs")
        return 0
    by_key: dict[tuple[str, int, str], dict[str, dict[str, float]]] = {}
    for payload in done:
        config = payload["config"]
        key = (str(config["dataset"]), int(config["width"]), str(config["arm"]))
        rows = {int(row["nfe"]): row for row in payload["rows"]}  # type: ignore[index]
        by_key.setdefault(key, {})[str(config["seed"])] = {nfe: float(rows[nfe]["sw2"]) for nfe in NFE_GRID}  # type: ignore[index]
    passed: list[tuple[str, int]] = []
    print(f"{'target':14s} {'width':>5s} {'arm':12s} {'n':>3s} {'NFE1':>14s} {'NFE2':>14s} {'NFE4':>14s} {'NFE8':>14s}")
    for name in TARGETS:
        for width in WIDTHS:
            arms = {arm: by_key.get((name, width, arm), {}) for arm in GATE_ARMS}
            if not all(arms.values()) or any(len(arms[arm]) < len(SEEDS) for arm in GATE_ARMS):
                print(f"{name:14s} {width:5d} incomplete: " + ", ".join(f"{arm}={len(arms[arm])}" for arm in GATE_ARMS))
                continue
            for arm in GATE_ARMS:
                seeds = sorted(arms[arm], key=int)
                cells = [np.asarray([arms[arm][seed][nfe] for seed in seeds]) for nfe in NFE_GRID]
                print(f"{name:14s} {width:5d} {arm:12s} {len(seeds):3d} " +
                      " ".join(f"{cell.mean():6.3f}±{cell.std(ddof=1):5.3f}" for cell in cells))
            baseline = arms["w2"]
            seeds = sorted(set(baseline) & set(arms["w2_pool"]) & set(arms["reflow"]))
            if not seeds:
                continue
            sample_done = next(payload for payload in done
                               if (payload["config"]["dataset"], int(payload["config"]["width"])) == (name, width)
                               and payload["config"]["arm"] == "w2")
            floor = float(sample_done["metrics"]["floor_sw2"])  # type: ignore[index]
            best_base = np.minimum(np.asarray([baseline[s][2] for s in seeds]),
                                   np.asarray([arms["w2_pool"][s][2] for s in seeds]))
            base_ok = float(np.median(best_base)) > 3.0 * floor
            gains = {arm: _paired([arms[arm][s][2] for s in seeds], [baseline[s][2] for s in seeds])
                     for arm in ("w2_pool", "reflow")}
            threshold = {arm: max(2.0 * gains[arm]["sem"], 0.05 * float(np.mean([baseline[s][2] for s in seeds])))
                         for arm in gains}
            wins = {arm: sum(arms[arm][s][2] < baseline[s][2] - threshold[arm] for s in seeds) for arm in gains}
            need = 4 if len(seeds) >= 5 else 3
            head = base_ok and any(wins[arm] >= need for arm in ("w2_pool", "reflow"))
            if head:
                passed.append((name, width))
            print(f"  gate: best baseline {np.median(best_base):.3f}, 3x floor {3*floor:.3f}, "
                  f"base_ok={base_ok}; " + "; ".join(
                      f"{arm} gain {gains[arm]['mean']:+.3f} (sem {gains[arm]['sem']:.3f}, T {threshold[arm]:.3f}, "
                      f"{wins[arm]}/{len(seeds)})" for arm in gains) + f" -> {'PASS' if head else 'no'}")
    print("\npassing instances: " + (", ".join(f"{name} w{width}" for name, width in passed) if passed else "none"))
    _atomic_json(OUT / "gate_summary.json", {"passing": passed, "completed": len(done)})
    return 0


# ---------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    global STEPS, SEEDS, OUT, SAVE_EVERY
    parser = argparse.ArgumentParser(description="Level 0 headroom gate")
    parser.add_argument("--smoke", action="store_true", help="eight steps, one seed, one target; checks persistence")
    parser.add_argument("--profile", action="store_true", help="short timed profile in a separate output directory")
    parser.add_argument("--profile-steps", type=int, default=100, help="steps for --profile")
    parser.add_argument("--run", action="store_true", help="run the full gate")
    parser.add_argument("--analyse", action="store_true", help="print the gate table and verdict")
    parser.add_argument("--targets", nargs="+", default=list(TARGETS))
    parser.add_argument("--widths", nargs="+", type=int, default=list(WIDTHS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--arms", nargs="+", default=list(GATE_ARMS))
    args = parser.parse_args(argv)
    if args.analyse:
        return analyse()
    if not args.smoke and not args.profile and not args.run:
        parser.error("choose --smoke, --profile, --run or --analyse")
    if args.smoke:
        STEPS = 8
        SAVE_EVERY = 4
        OUT = OUT.parent / "level0_gate_smoke"
        args.seeds = [0]
        args.targets = ["checkerboard4"]
        args.widths = [16]
    elif args.profile:
        STEPS = int(args.profile_steps)
        SAVE_EVERY = max(1, STEPS // 2)
        OUT = OUT.parent / "level0_gate_profile"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "gate.log"
    for name in args.targets:
        for width in args.widths:
            for seed in args.seeds:
                for arm in args.arms:
                    run_one(name, int(width), int(seed), arm, device, log_path)
    if args.smoke:
        print("smoke done; resume by re-running the same command")
        return 0
    if args.profile:
        print("profile done")
        return 0
    return analyse()


if __name__ == "__main__":
    raise SystemExit(main())
