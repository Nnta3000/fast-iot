"""
EN: **Level 0 Section 4 under the 2026-12-01 amendment.** Runs the six existing instances with the structural
    metrics and the model-aligned arms: MAC top-k, MAC-full, linear and residual-MLP learned costs, and a permuted-
    error control. The gate is not rerun and its `independent`/`w2`/`w2_pool` checkpoints are re-evaluated, not
    retrained.

    Every completed run writes `records.json` and `done.json`; training saves `state.pt` every 1,000 steps and resumes
    from it. Outputs are under `experiments/out/flow_matching_headroom/level0_section4/`.

CN: **2026-12-01 修订后的 Level 0 Section 4。** 在六个已有实例上运行结构指标与模型对齐臂：MAC top-k、
    MAC-full、线性/残差 MLP learned cost，以及打乱误差矩阵的 control。不重跑 gate；gate 的
    `independent`/`w2`/`w2_pool` checkpoint 只重新评估。每个完成运行写 records/done；训练每 1000 步写
    state.pt 并可恢复。

    python -m experiments.studies.flow_matching_headroom.level0_section4 --profile
    python -m experiments.studies.flow_matching_headroom.level0_section4 --run
    python -m experiments.studies.flow_matching_headroom.level0_section4 --analyse
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ot
import torch
from torch import nn

from experiments.harness.records import RunRecord, write_records
from experiments.studies.flow_matching.run import VelocityMLP
from experiments.studies.flow_matching_headroom.level0_gate import (
    BATCH,
    EMA_DECAY,
    SEEDS,
    STEPS,
    TARGETS,
    WIDTHS,
    _atomic_json,
    _atomic_torch,
    _append_log,
    _cfm_step,
    _commit,
    _data_for,
    _initial_state,
    _step_batch,
    _streams_for,
)
from experiments.studies.flow_matching_headroom.level0_metrics import evaluate_model

OUT = Path("experiments/out/flow_matching_headroom/level0_section4")
GATE = Path("experiments/out/flow_matching_headroom/level0_gate")
WARMUP = math.ceil(8192 / BATCH)
K_FRACTION = 0.3
PENALTIES = (1e-3, 1e-2)
LAMBDAS = (0.02, 0.08)
COST_ITERS = 50
PLAN_POOL = 128
SECTION4_NFE = (1, 2, 4, 8, 32)


@dataclass(frozen=True)
class ArmSpec:
    """EN: one pre-registered arm. CN: 一个预注册臂。"""
    name: str
    method: str
    base: str = ""
    lam: float = 0.0
    penalty: float = 0.0


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec("independent", "reuse"),
    ArmSpec("w2", "reuse"),
    ArmSpec("w2_pool", "reuse"),
    ArmSpec("mac_topk_lam002", "mac_topk", base="random", lam=0.02),
    ArmSpec("mac_topk_lam008", "mac_topk", base="random", lam=0.08),
    ArmSpec("batchot_mac_topk_lam002", "mac_topk", base="w2", lam=0.02),
    ArmSpec("batchot_mac_topk_lam008", "mac_topk", base="w2", lam=0.08),
    ArmSpec("mac_full", "mac_full"),
    ArmSpec("learned_cost_128_p1e-3", "linear", penalty=1e-3),
    ArmSpec("learned_cost_128_p1e-2", "linear", penalty=1e-2),
    ArmSpec("learned_cost_mlp_128_p1e-3", "mlp", penalty=1e-3),
    ArmSpec("learned_cost_mlp_128_p1e-2", "mlp", penalty=1e-2),
    ArmSpec("learned_cost_control_p1e-3", "control", penalty=1e-3),
    ArmSpec("learned_cost_control_p1e-2", "control", penalty=1e-2),
    ArmSpec("learned_cost_diag_128_p1e-3", "diag", penalty=1e-3),
    ArmSpec("learned_cost_diag_128_p1e-2", "diag", penalty=1e-2),
    ArmSpec("learned_cost_maha_128_p1e-3", "maha", penalty=1e-3),
    ArmSpec("learned_cost_maha_128_p1e-2", "maha", penalty=1e-2),
    ArmSpec("learned_cost_rbf_128_p1e-3", "rbf", penalty=1e-3),
    ArmSpec("learned_cost_rbf_128_p1e-2", "rbf", penalty=1e-2),
    ArmSpec("learned_cost_diag_control_128_p1e-3", "diag_control", penalty=1e-3),
    ArmSpec("learned_cost_diag_control_128_p1e-2", "diag_control", penalty=1e-2),
    ArmSpec("learned_cost_maha_control_128_p1e-3", "maha_control", penalty=1e-3),
    ArmSpec("learned_cost_maha_control_128_p1e-2", "maha_control", penalty=1e-2),
    ArmSpec("learned_cost_rbf_control_128_p1e-3", "rbf_control", penalty=1e-3),
    ArmSpec("learned_cost_rbf_control_128_p1e-2", "rbf_control", penalty=1e-2),
)


def _run_dir(name: str, width: int, seed: int, arm: str) -> Path:
    """EN: one run directory, also the resume unit. CN: 单次运行目录，也是恢复单元。"""
    return OUT / "runs" / f"{name}_w{width}_s{seed}_{arm}"


def _config(name: str, width: int, seed: int, spec: ArmSpec) -> dict[str, object]:
    """EN: frozen configuration recorded in every row. CN: 每行记录的冻结配置。"""
    return {"stage": "level0_section4", "dataset": name, "arm": spec.name, "seed": seed, "width": width,
            "steps": STEPS, "batch": BATCH, "k_fraction": K_FRACTION, "lambda": spec.lam,
            "penalty": spec.penalty, "base": spec.base, "pool": PLAN_POOL if spec.method in
            ("linear", "mlp", "control", "diag", "maha", "rbf", "diag_control", "maha_control", "rbf_control")
            else BATCH, "sinkhorn_iters": COST_ITERS,
            "sinkhorn_reg": 0.1, "ema": EMA_DECAY, "lr": 1e-3, "warmup": WARMUP,
            "nfe": 0, "device": "cuda" if torch.cuda.is_available() else "cpu", "commit": _commit()}


# ---------------------------------------------------------------------------------------------------
# Method pieces
# ---------------------------------------------------------------------------------------------------

def _w2_columns(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """EN: exact OT permutation on a batch. CN: 批内精确 OT 置换。"""
    a = x0.detach().cpu().numpy().astype(np.float64)
    b = x1.detach().cpu().numpy().astype(np.float64)
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    mass = np.full(len(a), 1.0 / len(a), dtype=np.float64)
    plan = np.asarray(ot.emd(mass, mass, cost, numItermax=2_000_000))
    columns = plan.argmax(axis=1)
    if np.unique(columns).size != len(columns):
        raise RuntimeError("exact OT did not return a permutation")
    return torch.as_tensor(columns, dtype=torch.long, device=x1.device)


def _mac_error_pairs(model: VelocityMLP, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """EN: per-pair MAC error, averaged over t=0 and t=1, stop-gradient. At t=1 the target is `x1-x0`, so the
    error is `x0 + (v(x1,1)-x1)`, not `x0 - (v(x1,1)-x1)`. CN: 每对 MAC 误差，t=0/1 平均，stop-grad；t=1 的误差
    是 `x0 + (v(x1,1)-x1)`，不是 `x0 - (v(x1,1)-x1)`。"""
    with torch.no_grad():
        zero = torch.zeros(x0.shape[0], 1, device=x0.device)
        one = torch.ones(x0.shape[0], 1, device=x0.device)
        left = model(x0, zero) + x0
        right = model(x1, one) - x1
        first = ((left - x1) ** 2).sum(1)
        second = ((x0 + right) ** 2).sum(1)
    return 0.5 * (first + second)


def _mac_error_matrix(model: VelocityMLP, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """EN: full B x B MAC error matrix, stop-gradient. At t=1 the target is `x1-x0`, so the error is
    `x0 + (v(x1,1)-x1)`, not `x0 - (v(x1,1)-x1)`. CN: 完整 B×B MAC 误差矩阵，stop-grad；t=1 的误差是
    `x0 + (v(x1,1)-x1)`，不是 `x0 - (v(x1,1)-x1)`。"""
    with torch.no_grad():
        zero = torch.zeros(x0.shape[0], 1, device=x0.device)
        one = torch.ones(x1.shape[0], 1, device=x1.device)
        left = model(x0, zero) + x0
        right = model(x1, one) - x1
        first = ((left[:, None, :] - x1[None, :, :]) ** 2).sum(-1)
        second = ((x0[:, None, :] + right[None, :, :]) ** 2).sum(-1)
    return 0.5 * (first + second)


def _sinkhorn_grad(cost: torch.Tensor, *, rel_reg: float = 0.1, iters: int = COST_ITERS) -> torch.Tensor:
    """EN: differentiable log-domain Sinkhorn, fixed 50 unrolled iterations. CN: 可微对数域 Sinkhorn，固定 50 次展开。"""
    side = int(cost.shape[0])
    centred = cost - cost.mean(1, keepdim=True) - cost.mean(0, keepdim=True) + cost.mean()
    eps = float(rel_reg) * float(centred.detach().std().clamp_min(1e-12))
    kernel = -centred / eps
    log_mass = -math.log(side)
    u = torch.zeros(side, dtype=cost.dtype, device=cost.device)
    v = torch.zeros(side, dtype=cost.dtype, device=cost.device)
    for _ in range(int(iters)):
        u = log_mass - torch.logsumexp(kernel + v[None, :], dim=1)
        v = log_mass - torch.logsumexp(kernel + u[:, None], dim=0)
    plan = torch.exp(kernel + u[:, None] + v[None, :])
    if not torch.isfinite(plan).all():
        raise FloatingPointError("learned-cost Sinkhorn produced a non-finite plan")
    if abs(float(plan.detach().sum()) - 1.0) > 1e-2:
        raise FloatingPointError("learned-cost Sinkhorn plan is not normalised")
    return plan


class LinearCost(nn.Module):
    """EN: c = ||x0 A^T - x1 B^T||^2, A and B initialised at identity. CN: 线性代价，A/B 从单位阵开始。"""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.eye(2))
        self.b = nn.Parameter(torch.eye(2))

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        left = x0 @ self.a.T
        right = x1 @ self.b.T
        return ((left[:, None, :] - right[None, :, :]) ** 2).sum(-1)

    def penalty(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: ||A-I||_F^2 + ||B-I||_F^2. CN: 同上。"""
        del x0, x1
        return (self.a - torch.eye(2, device=self.a.device)).square().sum() + \
               (self.b - torch.eye(2, device=self.b.device)).square().sum()

    def drift(self, x0: torch.Tensor, x1: torch.Tensor) -> float:
        """EN: sqrt penalty. CN: penalty 的平方根。"""
        return float(self.penalty(x0, x1).detach().sqrt())


class _Residual(nn.Module):
    """EN: x -> x + MLP(x), last layer zero-initialised, so the start is exactly identity. CN: 残差嵌入，最后一层零初始化。"""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """EN: residual embedding. CN: 残差嵌入。"""
        return x + self.net(x)


class MlpCost(nn.Module):
    """EN: two residual embeddings f, g; c = ||f(x0)-g(x1)||^2. CN: 两个残差嵌入的代价。"""

    def __init__(self) -> None:
        super().__init__()
        self.f = _Residual()
        self.g = _Residual()

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        left = self.f(x0)
        right = self.g(x1)
        return ((left[:, None, :] - right[None, :, :]) ** 2).sum(-1)

    def penalty(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: mean squared residual of f/g from identity on the pool. CN: f/g 相对恒等的均方残差。"""
        return ((self.f(x0) - x0) ** 2).sum(1).mean() + ((self.g(x1) - x1) ** 2).sum(1).mean()

    def drift(self, x0: torch.Tensor, x1: torch.Tensor) -> float:
        """EN: sqrt penalty. CN: penalty 平方根。"""
        return float(self.penalty(x0, x1).detach().sqrt())


class DiagCost(nn.Module):
    """EN: c = Σ exp(log_w_k) (x0_k - x1_k)^2, initialised at W2. CN: 对角学习代价，初始为 W2。"""

    def __init__(self) -> None:
        super().__init__()
        self.log_weights = nn.Parameter(torch.zeros(2))

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        difference = x0[:, None, :] - x1[None, :, :]
        return (difference.square() * self.log_weights.exp()[None, None, :]).sum(-1)

    def penalty(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: squared deviation of the weights from one. CN: 权重相对 1 的平方偏差。"""
        del x0, x1
        return (self.log_weights.exp() - 1.0).square().sum()

    def drift(self, x0: torch.Tensor, x1: torch.Tensor) -> float:
        """EN: sqrt penalty. CN: penalty 的平方根。"""
        return float(self.penalty(x0, x1).detach().sqrt())


class MahalanobisCost(nn.Module):
    """EN: c = (x0-x1)^T W (x0-x1), W = L L^T, initialised at W2. CN: 全 Mahalanobis，初始为 W2。"""

    def __init__(self) -> None:
        super().__init__()
        self.lower = nn.Parameter(torch.eye(2))

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        difference = x0[:, None, :] - x1[None, :, :]
        transformed = difference @ self.lower.T
        return transformed.square().sum(-1)

    def penalty(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: ||W-I||_F^2. CN: ||W-I||_F^2。"""
        del x0, x1
        matrix = self.lower @ self.lower.T
        return (matrix - torch.eye(2, device=matrix.device)).square().sum()

    def drift(self, x0: torch.Tensor, x1: torch.Tensor) -> float:
        """EN: sqrt penalty. CN: penalty 的平方根。"""
        return float(self.penalty(x0, x1).detach().sqrt())


class RbfCost(nn.Module):
    """EN: W2 plus a learned residual ARD-RBF term; alpha=0 at initialisation, so it starts exactly at W2. CN:
    W2 加学习到的残差 ARD-RBF；初始 alpha=0，故从 W2 精确开始。"""

    def __init__(self) -> None:
        super().__init__()
        self.log_length = nn.Parameter(torch.zeros(2))
        self.raw_alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        difference = x0[:, None, :] - x1[None, :, :]
        squared = difference.square()
        alpha = torch.nn.functional.softplus(self.raw_alpha) - torch.nn.functional.softplus(
            torch.zeros((), device=self.raw_alpha.device))
        rbf = 1.0 - torch.exp(-0.5 * (squared / self.log_length.exp().square()[None, None, :]).sum(-1))
        return squared.sum(-1) + alpha * rbf

    def penalty(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: alpha^2 plus mean squared log-length deviation. CN: alpha^2 与 log 长度偏差均方。"""
        del x0, x1
        return self.raw_alpha.square() + self.log_length.square().mean()

    def drift(self, x0: torch.Tensor, x1: torch.Tensor) -> float:
        """EN: sqrt penalty. CN: penalty 的平方根。"""
        return float(self.penalty(x0, x1).detach().sqrt())


def _make_cost(method: str) -> nn.Module:
    """EN: construct a learned cost family. CN: 构造一个学习代价族。"""
    base = method.replace("_control", "")
    if base == "linear":
        return LinearCost()
    if base == "mlp":
        return MlpCost()
    if base == "diag":
        return DiagCost()
    if base == "maha":
        return MahalanobisCost()
    if base == "rbf":
        return RbfCost()
    raise ValueError(f"unknown learned cost method: {method!r}")


def _weighted_cfm_step(model: VelocityMLP, optimiser: torch.optim.Optimizer, x0: torch.Tensor, x1: torch.Tensor,
                       t: torch.Tensor, weights: torch.Tensor) -> None:
    """EN: weighted CFM update. CN: 加权 CFM 更新。"""
    x_t = (1.0 - t) * x0 + t * x1
    per_pair = ((model(x_t, t) - (x1 - x0)) ** 2).mean(1)
    loss = (weights * per_pair).sum() / weights.sum()
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()


# ---------------------------------------------------------------------------------------------------
# State and records
# ---------------------------------------------------------------------------------------------------

def _save_state(path: Path, *, step: int, spec: ArmSpec, name: str, width: int, seed: int,
                state: dict[str, object], method_state: dict[str, object], stats: dict[str, float]) -> None:
    """EN: atomic resume state. CN: 原子恢复状态。"""
    payload = {"step": step, "arm": spec.name, "target": name, "width": width, "seed": seed,
               "model": state["model"].state_dict(), "optimiser": state["optimiser"].state_dict(),
               "ema": state["ema"].model.state_dict(), "method": method_state, "stats": stats,
               "config": _config(name, width, seed, spec)}
    _atomic_torch(path, payload)


def _load_state(path: Path, state: dict[str, object], spec: ArmSpec) -> tuple[int, dict[str, object], dict[str, float]]:
    """EN: restore model/optimiser/EMA; method modules are loaded by the caller. CN: 恢复模型/优化器/EMA；方法模块由调用者加载。"""
    del spec
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state["model"].load_state_dict(payload["model"])
    state["optimiser"].load_state_dict(payload["optimiser"])
    state["ema"].model.load_state_dict(payload["ema"])
    return int(payload["step"]), dict(payload["method"]), {k: float(v) for k, v in payload["stats"].items()}


def _optimizer_to(optimiser: torch.optim.Optimizer, device: str) -> None:
    """EN: move resumed optimizer state to the parameter device. CN: 把恢复的优化器状态移到参数设备。"""
    for state in optimiser.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _write_records(out_dir: Path, name: str, width: int, seed: int, spec: ArmSpec,
                   rows: list[dict[str, float]], plan: dict[str, float], stats: dict[str, float]) -> None:
    """EN: write per-NFE records for one run. CN: 写一次运行的逐 NFE 记录。"""
    records = [RunRecord(study="flow_matching_headroom_level0_section4", geometry=name, arm=spec.name,
                         k=2, m=BATCH, draw=int(seed),
                         metrics={**row, **plan, **stats, "width": float(width)},
                         config={**_config(name, width, seed, spec), "nfe": int(row["nfe"])}, extra={})
               for row in rows]
    write_records(out_dir / "records.json", records,
                  provenance={"question": "amended Level 0 Section 4: structural metrics and model-aligned couplings",
                              "protocol": "LEVEL0_PROTOCOL.md", "target": name, "width": width, "seed": seed,
                              "arm": spec.name, "steps": STEPS, "commit": _commit(),
                              "note": "gate not rerun; baselines re-evaluated from gate checkpoints"})


def _done(out_dir: Path, name: str, width: int, seed: int, spec: ArmSpec, rows: list[dict[str, float]],
          plan: dict[str, float], stats: dict[str, float]) -> None:
    """EN: atomic done marker. CN: 原子完成标记。"""
    _atomic_json(out_dir / "done.json", {"status": "ok", "config": _config(name, width, seed, spec),
                                         "rows": rows, "plan": plan, "metrics": stats, "finished": time.time()})


# ---------------------------------------------------------------------------------------------------
# Baseline reuse
# ---------------------------------------------------------------------------------------------------

def _reuse_baseline(name: str, width: int, seed: int, spec: ArmSpec, device: str, log_path: Path) -> bool:
    """EN: evaluate the existing gate checkpoint, do not train. CN: 评估已有 gate checkpoint，不训练。"""
    out_dir = _run_dir(name, width, seed, spec.name)
    if (out_dir / "done.json").exists():
        _append_log(log_path, f"skip {name} w{width} s{seed} {spec.name}: done")
        return True
    gate = GATE / "runs" / f"{name}_w{width}_s{seed}_{spec.name}" / "state.pt"
    if not gate.exists():
        raise FileNotFoundError(gate)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = torch.load(gate, map_location="cpu", weights_only=False)
    model = VelocityMLP(dim=2, hidden=int(width)).to(device)
    model.load_state_dict(payload["ema"])
    rows = evaluate_model(model, name, seed, device, nfes=SECTION4_NFE)
    plan = _diagnose(spec, model, None, name, width, seed, device)
    gate_stats = torch.load(GATE / "runs" / f"{name}_w{width}_s{seed}_{spec.name}" / "state.pt",
                            map_location="cpu", weights_only=False).get("stats", {})
    stats = {f"gate_{key}": float(value) for key, value in gate_stats.items()}
    stats["reused_from_gate"] = 1.0
    _write_records(out_dir, name, width, seed, spec, rows, plan, stats)
    _done(out_dir, name, width, seed, spec, rows, plan, stats)
    _append_log(log_path, f"reuse {name} w{width} s{seed} {spec.name}: " +
                " ".join(f"NFE{int(row['nfe'])}={row['in_support']:.2f}/{row['coverage']:.2f}" for row in rows))
    return True


# ---------------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------------

def _exact_columns(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """EN: exact columns for diagnostics. CN: 诊断用精确列。"""
    return _w2_columns(x0, x1)


def _plan_props(rows_x0: torch.Tensor, pool_x1: torch.Tensor, columns: torch.Tensor,
                exact: torch.Tensor | None = None) -> dict[str, float]:
    """EN: distinct partners, MSD and exact-W2 agreement. CN: 不同伙伴、MSD、与精确 W2 一致率。"""
    chosen = pool_x1[columns]
    msd = float(((chosen - rows_x0) ** 2).sum(1).mean())
    distinct = float(torch.unique(columns).numel()) / float(len(columns))
    agreement = float((columns == exact).float().mean()) if exact is not None else float("nan")
    return {"plan_distinct": distinct, "plan_msd": msd, "plan_w2_agreement": agreement}


def _diagnose(spec: ArmSpec, model: VelocityMLP | None, cost: nn.Module | None, name: str, width: int,
              seed: int, device: str) -> dict[str, float]:
    """EN: fixed-batch plan diagnostics for one arm. CN: 单臂固定批次计划诊断。"""
    streams = _streams_for(name, seed)
    data = _data_for(name)
    x0_np, x1_np, _ = _step_batch(streams, data, 0)
    x0 = torch.as_tensor(x0_np, dtype=torch.float32, device=device)
    x1 = torch.as_tensor(x1_np, dtype=torch.float32, device=device)
    exact = _exact_columns(x0, x1)
    if spec.method == "reuse" and spec.name == "independent":
        columns = torch.arange(BATCH, device=device)
        return _plan_props(x0, x1, columns, exact)
    if spec.method == "reuse" and spec.name == "w2":
        return _plan_props(x0, x1, exact, exact)
    if spec.method == "reuse" and spec.name == "w2_pool":
        pool_x0 = torch.as_tensor(streams.noise[0], dtype=torch.float32, device=device)
        pool_x1 = torch.as_tensor(data[streams.data[0]], dtype=torch.float32, device=device)
        cost_matrix = ((pool_x0[:, None, :] - pool_x1[None, :, :]) ** 2).sum(-1)
        from experiments.studies.flow_matching_headroom.cifar import _sinkhorn_log
        plan, _, _ = _sinkhorn_log(cost_matrix, 0.1, 300)
        generator = torch.Generator(device=device).manual_seed(seed_int_diag(name, width, seed, "w2pool"))
        columns = torch.multinomial(plan.float(), 1, generator=generator).squeeze(1)
        rows = torch.arange(BATCH, device=device)
        exact_pool = _exact_columns(pool_x0, pool_x1)
        return _plan_props(pool_x0[rows], pool_x1, columns[rows], exact_pool[rows])
    if spec.method == "mac_topk":
        if spec.base == "w2":
            base_x1 = x1[exact]
            columns = torch.arange(BATCH, device=device)
            return _plan_props(x0, base_x1, columns, columns)
        columns = torch.arange(BATCH, device=device)
        return _plan_props(x0, x1, columns, exact)
    if spec.method == "mac_full":
        assert model is not None
        error = _mac_error_matrix(model, x0, x1)
        from experiments.studies.flow_matching_headroom.cifar import _sinkhorn_log
        plan, _, _ = _sinkhorn_log(error, 0.1, 300)
        generator = torch.Generator(device=device).manual_seed(seed_int_diag(name, width, seed, "macfull"))
        columns = torch.multinomial(plan.float(), 1, generator=generator).squeeze(1)
        return _plan_props(x0, x1, columns, exact)
    if spec.method in ("linear", "mlp", "control", "diag", "maha", "rbf",
                       "diag_control", "maha_control", "rbf_control"):
        assert cost is not None
        pool_x0 = x0[:PLAN_POOL]
        pool_x1 = x1[:PLAN_POOL]
        exact_pool = _exact_columns(pool_x0, pool_x1)
        plan = _sinkhorn_grad(cost(pool_x0, pool_x1), rel_reg=0.1, iters=COST_ITERS).detach()
        generator = torch.Generator(device=device).manual_seed(seed_int_diag(name, width, seed, spec.name))
        rows = torch.randint(0, PLAN_POOL, (BATCH,), generator=generator, device=device)
        columns = torch.multinomial(plan[rows], 1, generator=generator).squeeze(1)
        return _plan_props(pool_x0[rows], pool_x1, columns, exact_pool[rows])
    return {"plan_distinct": float("nan"), "plan_msd": float("nan"), "plan_w2_agreement": float("nan")}


def seed_int_diag(name: str, width: int, seed: int, key: str) -> int:
    """EN: local diagnostic seed. CN: 本地诊断种子。"""
    from experiments.studies.flow_matching.seeds import seed_int
    return seed_int(name, "level0-diag", int(width), int(seed), key)


# ---------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------

def _train(name: str, width: int, seed: int, spec: ArmSpec, device: str, log_path: Path) -> bool:
    """EN: train one Section 4 arm with resume. CN: 训练一个 Section 4 臂并可恢复。"""
    out_dir = _run_dir(name, width, seed, spec.name)
    if (out_dir / "done.json").exists():
        _append_log(log_path, f"skip {name} w{width} s{seed} {spec.name}: done")
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.pt"
    streams = _streams_for(name, seed)
    data = _data_for(name)
    state = _initial_state(name, width, seed, "level0-model")
    stats: dict[str, float] = {"train_seconds": 0.0, "coupling_seconds": 0.0, "plan_seconds": 0.0,
                               "extra_forward_evals": 0.0}
    if spec.method in ("linear", "mlp", "control", "diag", "maha", "rbf",
                       "diag_control", "maha_control", "rbf_control"):
        cost: nn.Module = _make_cost(spec.method).to(device)
        cost_opt = torch.optim.Adam(cost.parameters(), lr=1e-3)
        generator = torch.Generator(device=device).manual_seed(seed_int_diag(name, width, seed, spec.name))
    elif spec.method == "mac_full":
        cost = None  # type: ignore[assignment]
        cost_opt = None  # type: ignore[assignment]
        generator = torch.Generator(device=device).manual_seed(seed_int_diag(name, width, seed, spec.name))
    else:
        cost = None  # type: ignore[assignment]
        cost_opt = None  # type: ignore[assignment]
        generator = None
    start = 0
    method_saved: dict[str, object] = {}
    if state_path.exists():
        start, method_saved, stats_saved = _load_state(state_path, state, spec)
        stats.update(stats_saved)
        if isinstance(method_saved.get("generator_state"), torch.Tensor) and generator is not None:
            generator.set_state(method_saved["generator_state"])
        _append_log(log_path, f"resume {name} w{width} s{seed} {spec.name} at {start}")
    model = state["model"].to(device)
    optimiser = state["optimiser"]
    ema = state["ema"]
    ema.model.to(device)
    _optimizer_to(optimiser, device)
    if cost is not None:
        cost.to(device)
        if isinstance(method_saved.get("cost"), dict):
            cost.load_state_dict(method_saved["cost"])  # type: ignore[arg-type]
        assert cost_opt is not None
        if isinstance(method_saved.get("cost_optimiser"), dict):
            cost_opt.load_state_dict(method_saved["cost_optimiser"])  # type: ignore[arg-type]
        _optimizer_to(cost_opt, device)

    started = time.perf_counter()
    for step in range(int(start), STEPS):
        x0_np, x1_np, t_np = _step_batch(streams, data, step)
        x0 = torch.as_tensor(x0_np, dtype=torch.float32, device=device)
        x1 = torch.as_tensor(x1_np, dtype=torch.float32, device=device)
        t = torch.as_tensor(t_np, dtype=torch.float32, device=device)
        coupling_started = time.perf_counter()
        if spec.method == "mac_topk":
            if step < WARMUP:
                weights = torch.ones(BATCH, device=device)
                _cfm_step(model, optimiser, x0, x1, t)
            else:
                if spec.base == "w2":
                    plan_started = time.perf_counter()
                    columns = _w2_columns(x0, x1)
                    stats["plan_seconds"] += time.perf_counter() - plan_started
                    x1_base = x1[columns]
                else:
                    x1_base = x1
                error = _mac_error_pairs(ema.model, x0, x1_base)
                k = max(1, int(K_FRACTION * BATCH))
                selected = torch.topk(error, k, largest=False).indices
                weights = torch.ones(BATCH, device=device)
                weights[selected] = 1.0 + spec.lam
                stats["extra_forward_evals"] += 2.0
                _weighted_cfm_step(model, optimiser, x0, x1_base, t, weights)
        elif spec.method == "mac_full":
            if step < WARMUP:
                _cfm_step(model, optimiser, x0, x1, t)
            else:
                error = _mac_error_matrix(ema.model, x0, x1)
                from experiments.studies.flow_matching_headroom.cifar import _sinkhorn_log
                plan, _, _ = _sinkhorn_log(error, 0.1, 300)
                assert generator is not None
                columns = torch.multinomial(plan.float(), 1, generator=generator).squeeze(1)
                stats["extra_forward_evals"] += 2.0
                _cfm_step(model, optimiser, x0, x1[columns], t)
        elif spec.method in ("linear", "mlp", "control", "diag", "maha", "rbf",
                            "diag_control", "maha_control", "rbf_control"):
            assert cost is not None and cost_opt is not None and generator is not None
            pool_x0 = x0[:PLAN_POOL]
            pool_x1 = x1[:PLAN_POOL]
            error = _mac_error_matrix(ema.model, pool_x0, pool_x1)
            if spec.method == "control" or spec.method.endswith("_control"):
                permutation = torch.randperm(error.numel(), generator=generator, device=device)
                error = error.flatten()[permutation].reshape_as(error)
            error = (error - error.mean()) / error.std().clamp_min(1e-6)
            matrix = cost(pool_x0, pool_x1)
            plan = _sinkhorn_grad(matrix, rel_reg=0.1, iters=COST_ITERS)
            cost_loss = (plan * error).sum() + spec.penalty * cost.penalty(pool_x0, pool_x1)
            cost_opt.zero_grad(set_to_none=True)
            cost_loss.backward()
            cost_opt.step()
            with torch.no_grad():
                rows = torch.randint(0, PLAN_POOL, (BATCH,), generator=generator, device=device)
                columns = torch.multinomial(plan.detach()[rows], 1, generator=generator).squeeze(1)
                entropy = float(-(plan.detach() * torch.log(plan.detach().clamp_min(1e-12))).sum()
                                / math.log(PLAN_POOL * PLAN_POOL))
            stats["plan_entropy_sum"] = stats.get("plan_entropy_sum", 0.0) + entropy
            stats["drift_sum"] = stats.get("drift_sum", 0.0) + cost.drift(pool_x0, pool_x1)
            stats["extra_forward_evals"] += 2.0
            _cfm_step(model, optimiser, pool_x0[rows], pool_x1[columns], t[rows])
        else:
            raise ValueError(spec.method)
        ema.update(model)
        stats["coupling_seconds"] += time.perf_counter() - coupling_started
        if (step + 1) % 1000 == 0 or (step + 1) == STEPS:
            stats["train_seconds"] += time.perf_counter() - started
            started = time.perf_counter()
            method_state: dict[str, object] = {}
            if cost is not None:
                method_state["cost"] = cost.state_dict()
                method_state["cost_optimiser"] = cost_opt.state_dict() if cost_opt is not None else {}
                method_state["generator_state"] = generator.get_state().cpu() if generator is not None else None
            elif generator is not None:
                method_state["generator_state"] = generator.get_state().cpu()
            _save_state(state_path, step=step + 1, spec=spec, name=name, width=width, seed=seed,
                        state=state, method_state=method_state, stats=stats)
    stats["train_seconds"] += time.perf_counter() - started
    if cost is not None:
        stats["plan_entropy_mean"] = stats.pop("plan_entropy_sum", 0.0) / max(1, STEPS)
        stats["drift_mean"] = stats.pop("drift_sum", 0.0) / max(1, STEPS)
        stats["drift_final"] = cost.drift(x0[:PLAN_POOL], x1[:PLAN_POOL])
    plan = _diagnose(spec, ema.model, cost, name, width, seed, device)
    rows = evaluate_model(ema.model, name, seed, device, nfes=SECTION4_NFE)
    _write_records(out_dir, name, width, seed, spec, rows, plan, stats)
    _done(out_dir, name, width, seed, spec, rows, plan, stats)
    _append_log(log_path, f"done {name} w{width} s{seed} {spec.name}: " +
                " ".join(f"NFE{int(row['nfe'])}={row['in_support']:.2f}/{row['coverage']:.2f}" for row in rows))
    return True


# ---------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="Level 0 Section 4")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--targets", nargs="+", default=list(TARGETS))
    parser.add_argument("--widths", nargs="+", type=int, default=list(WIDTHS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--arms", nargs="+", default=[spec.name for spec in ARMS])
    args = parser.parse_args(argv)
    if not args.run and not args.profile:
        parser.error("choose --run or --profile")
    global STEPS, OUT
    if args.profile:
        STEPS = 100
        OUT = OUT.parent / "level0_section4_profile"
        args.seeds = [0]
        args.targets = ["gaussians25"]
        args.widths = [16]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "section4.log"
    selected = [spec for spec in ARMS if spec.name in set(args.arms)]
    for name in args.targets:
        for width in args.widths:
            for seed in args.seeds:
                for spec in selected:
                    if spec.method == "reuse":
                        _reuse_baseline(name, int(width), int(seed), spec, device, log_path)
                    else:
                        _train(name, int(width), int(seed), spec, device, log_path)
    if args.profile:
        print("profile done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
