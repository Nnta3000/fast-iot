"""
EN: **CIFAR-10 learned-cost battery (server script).**

    Same model, loss, optimiser, 50k steps, batch 128, seeds and FID protocol as `cifar.py`, but the pairing
    comes from a *learned* cost instead of squared Euclidean or the model-error matrix. Three cost families,
    each initialised at squared Euclidean, so the first cost matrix is exactly the W2 cost:

      `learned_diag`      c = sum_p exp(u_p) (z_p - x_p)^2, per-pixel diagonal weights (3,072 parameters).
      `learned_maha`      W = (I + P V)(I + P V)^T, a rank-8 PSD update in a fixed random pixel subspace
                          (P: 3,072 x 8 fixed, V: 8 x 3,072 learned).
      `learned_maha_pool` c = ||z-x||^2 + ||q(I+U)||^2 - ||q||^2 with q = pool(z)-pool(x), a full
                          Mahalanobis residual on 8x8 average-pooled images (U: 192 x 192).

    The cost is trained by the Level 0 Section 4 rule: plan-weighted MAC error,
    `loss = <pi_theta, E_norm> + penalty * ||theta - theta_identity||^2`, with `pi_theta` the log-domain
    Sinkhorn plan under `c_theta` and `E` the EMA model's pairwise MAC error. The flow then trains on pairs
    sampled from `pi_theta`. This is **not** inverse-OT regret and it has no observed target plan.

    Each learned arm has a control with the same module and the same number of parameters, but the rows of
    `E` are permuted before the cost update. A gain over the control is evidence that the cost learned useful
    structure rather than merely extra capacity.

    The script writes a checkpoint and `records.json` after every seed, and a resumable `state.pt` every
    `--save-every` steps, so a queue restart loses at most one save interval.

CN: **CIFAR-10 学习代价 battery（服务器脚本）。** 与 `cifar.py` 相同的模型、损失、优化器、50k 步、batch 128、
    种子与 FID 协议，只把配对换成学习代价。三个代价族均从平方欧氏精确初始化：`learned_diag`（逐像素对角）、
    `learned_maha`（低秩 PSD 残差）、`learned_maha_pool`（8×8 池化后的全 Mahalanobis 残差）。代价按
    Level 0 Section 4 规则训练：计划加权 MAC error 加参数偏离惩罚；flow 在计划采样的对上训练。每个学习臂都有
    同参数量的打乱 error 控制。不是 inverse-OT regret，也没有观测目标计划。

    python -m experiments.studies.flow_matching_headroom.cifar_learned --smoke
    python -m experiments.studies.flow_matching_headroom.cifar_learned --profile-steps 10 --arms learned_diag
    python -m experiments.studies.flow_matching_headroom.cifar_learned --steps 50000 --arms learned_maha --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.harness.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching.seeds import seed_int
from experiments.studies.flow_matching_headroom.cifar import (
    BATCH,
    LR,
    OUT,
    DiT,
    _Average,
    _Inception,
    _Rng,
    _Stream,
    _commit,
    _fid_reference,
    _frechet,
    _load_uint8,
    _mac_cost,
    _quantise,
    _sample,
    _step,
    _straightness,
)

STEPS = 50_000
ARMS = (
    "learned_diag", "learned_maha", "learned_maha_pool",
    "learned_diag_control", "learned_maha_control", "learned_maha_pool_control",
)
PENALTIES = (1e-2,)


def _base_arm(arm: str) -> str:
    """EN: strip the control suffix. CN: 去掉 control 后缀。"""
    return arm.replace("_control", "")


def _pooled(x: torch.Tensor) -> torch.Tensor:
    """EN: 8x8 average-pooled image, flattened to 192 features. CN: 8×8 平均池化后展平为 192 维。"""
    return F.avg_pool2d(x, 4).flatten(1)


def _sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """EN: differentiable squared distances, `(a_i-b_j)^2` summed over features. CN: 可微平方距离。"""
    a = a.flatten(1)
    b = b.flatten(1)
    return (a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2.0 * a @ b.T).clamp_min(0.0)


class DiagCost(nn.Module):
    """EN: per-pixel diagonal cost `sum_p exp(u_p)(z_p-x_p)^2`; `u=0` is squared Euclidean.
    CN: 逐像素对角代价；`u=0` 即平方欧氏。"""

    def __init__(self, dimension: int = 3 * 32 * 32) -> None:
        super().__init__()
        self.log_weights = nn.Parameter(torch.zeros(dimension))

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        weights = self.log_weights.exp()
        a = x0.flatten(1)
        b = x1.flatten(1)
        return ((a.square() * weights).sum(1)[:, None]
                + (b.square() * weights).sum(1)[None, :]
                - 2.0 * ((a * weights) @ b.T)).clamp_min(0.0)

    def penalty(self) -> torch.Tensor:
        """EN: squared deviation of the weights from one. CN: 权重相对 1 的平方偏差。"""
        return (self.log_weights.exp() - 1.0).square().sum()

    def drift(self) -> float:
        """EN: sqrt penalty. CN: penalty 的平方根。"""
        return float(self.penalty().detach().sqrt())


class LowRankMahalanobisCost(nn.Module):
    """EN: low-rank PSD metric `W = A A^T` with `A = I + P V`. `P` is a fixed random `(3072, rank)`
    projection and `V` is the learned `(rank, 3072)` matrix. `V=0` is exactly squared Euclidean, and the
    fixed projection keeps the gradient at zero nonzero: a zero-initialised residual `||dU||^2` would be
    stationary at `U=0` and never learn. CN: 低秩 PSD 度量 `W = A A^T`，`A = I + P V`；`P` 为固定随机投影，
    `V` 可学习。`V=0` 精确等于平方欧氏；固定投影保证零点的梯度非零（若用 `||dU||^2`，`U=0` 是驻点，永远学不动）。"""

    def __init__(self, dimension: int = 3 * 32 * 32, rank: int = 8) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        projection = torch.randn(dimension, rank, generator=generator) / math.sqrt(dimension)
        self.register_buffer("projection", projection)
        self.coefficients = nn.Parameter(torch.zeros(rank, dimension))

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        """EN: `x (I + P V)`. CN: `x (I + P V)`。"""
        flat = x.flatten(1)
        return flat + (flat @ self.projection) @ self.coefficients

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        return _sqdist(self._transform(x0), self._transform(x1))

    def penalty(self) -> torch.Tensor:
        """EN: squared Frobenius norm of the learned coefficients. CN: 学习系数的平方 Frobenius 范数。"""
        return self.coefficients.square().sum()

    def drift(self) -> float:
        """EN: sqrt penalty. CN: penalty 的平方根。"""
        return float(self.penalty().detach().sqrt())


class PooledMahalanobisCost(nn.Module):
    """EN: full Mahalanobis residual on 8x8 average-pooled images, `c = ||z-x||^2 + ||q A||^2 - ||q||^2`
    with `q = pool(z)-pool(x)` and `A = I + U`. `U=0` is exactly squared Euclidean and the gradient at zero
    is nonzero; the subtraction removes the pooled W2 term that `A=I` would otherwise add.
    CN: 8×8 池化图像上的全 Mahalanobis 残差；`A=I+U`，`U=0` 精确等于平方欧氏且零点梯度非零；减去
    `||q||^2` 是为了去掉 `A=I` 时多加的池化 W2 项。"""

    def __init__(self, pooled_dimension: int = 3 * 8 * 8) -> None:
        super().__init__()
        self.matrix = nn.Parameter(torch.zeros(pooled_dimension, pooled_dimension))

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """EN: cost matrix. CN: 代价矩阵。"""
        base = _sqdist(x0, x1)
        pooled0 = _pooled(x0)
        pooled1 = _pooled(x1)
        transformed0 = pooled0 + pooled0 @ self.matrix
        transformed1 = pooled1 + pooled1 @ self.matrix
        return base + _sqdist(transformed0, transformed1) - _sqdist(pooled0, pooled1)

    def penalty(self) -> torch.Tensor:
        """EN: squared Frobenius norm of the residual matrix. CN: 残差矩阵的平方 Frobenius 范数。"""
        return self.matrix.square().sum()

    def drift(self) -> float:
        """EN: sqrt penalty. CN: penalty 的平方根。"""
        return float(self.penalty().detach().sqrt())


def _make_cost(arm: str) -> nn.Module:
    """EN: construct the learned cost for an arm (controls use the same module). CN: 构造臂的学习代价。"""
    base = _base_arm(arm)
    if base == "learned_diag":
        return DiagCost()
    if base == "learned_maha":
        return LowRankMahalanobisCost()
    if base == "learned_maha_pool":
        return PooledMahalanobisCost()
    raise ValueError(f"unknown learned arm: {arm!r}")


def _sinkhorn_grad(cost: torch.Tensor, rel_reg: float, iters: int, tol: float = 1e-3,
                   check: int = 20) -> tuple[torch.Tensor, float, int]:
    """EN: differentiable log-domain Sinkhorn. The `cifar._sinkhorn_log` version is `@torch.no_grad` and is
    correct for `mac_full`/`w2_sinkhorn`, but it silently detaches the plan from a learned cost. The learned
    battery needs the plan graph so the cost parameters receive the plan-weighted error gradient.
    CN: 可微对数域 Sinkhorn。`cifar._sinkhorn_log` 是 `@torch.no_grad`，对 `mac_full`/`w2_sinkhorn` 正确，但会把
    计划从学习代价上静默断开；learned battery 需要计划图，使代价参数获得计划加权误差梯度。"""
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
            if float((plan.sum(1) - 1.0 / side).abs().sum().detach()) < tol:
                break
    plan = torch.exp(kernel + u[:, None] + v[None, :])
    error = float((plan.sum(1) - 1.0 / side).abs().sum().detach())
    total = float(plan.sum().detach())
    if not (math.isfinite(error) and math.isfinite(total) and abs(total - 1.0) < 1e-2):
        raise FloatingPointError(f"Sinkhorn plan invalid: sum {total}, error {error}, eps {eps}")
    return plan, error, iteration


def _optimizer_to(optimiser: torch.optim.Optimizer, device: str) -> None:
    """EN: move restored optimiser state to the parameter device. CN: 把恢复的优化器状态移到参数设备。"""
    for state in optimiser.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def _save_state(path: Path, payload: dict[str, object]) -> None:
    """EN: atomic state write. CN: 原子写状态。"""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _train(arm: str, seed: int, penalty: float, args: argparse.Namespace, images: np.ndarray, device: str,
           log: RunLog, steps: int, out_dir: Path) -> tuple[nn.Module, dict[str, float]]:
    """EN: train one learned-cost flow and return the evaluation EMA. CN: 训练一个学习代价 flow，返回评估 EMA。"""
    base = _base_arm(arm)
    label = f"{arm} p{penalty:g} s{seed}"
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed_int("cifar", seed))  # same initialisation for every arm at this seed
    model = DiT(dim=args.dim, depth=args.depth).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR)
    ema_eval = _Average(model, args.ema_eval)
    ema_couple = _Average(model, args.ema_couple)
    stream = _Stream(images, args.batch, str(seed), device)
    rng = _Rng(str(seed), device)
    cost = _make_cost(arm).to(device)
    cost_opt = torch.optim.Adam(cost.parameters(), lr=args.cost_lr)
    generator = torch.Generator(device=device).manual_seed(seed_int("cifar-learned-pair", base, seed))
    stats: dict[str, list[float]] = defaultdict(list)
    warmup = args.warmup if args.warmup is not None else stream.per_epoch
    warmup = min(int(warmup), max(1, int(steps) // 2))
    state_path = out_dir / f"{arm}_p{penalty:g}_s{seed}_state.pt"
    checkpoint = out_dir / f"{arm}_p{penalty:g}_s{seed}_t{steps}.pt"
    start = 0
    train_seconds = 0.0
    coupling_seconds = 0.0
    if args.resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if int(saved.get("step", -1)) >= int(steps):
            ema_eval.model.load_state_dict(saved["ema_eval"])
            log.line(f"[{label}] completed checkpoint found; skipping training")
            return ema_eval.model, dict(saved["metrics"])
    if args.resume and state_path.exists():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        start = int(saved["step"])
        model.load_state_dict(saved["model"])
        optimiser.load_state_dict(saved["optimiser"])
        _optimizer_to(optimiser, device)
        ema_eval.model.load_state_dict(saved["ema_eval"])
        ema_eval.updates = int(saved["ema_eval_updates"])
        ema_couple.model.load_state_dict(saved["ema_couple"])
        ema_couple.updates = int(saved["ema_couple_updates"])
        cost.load_state_dict(saved["cost"])
        cost_opt.load_state_dict(saved["cost_optimiser"])
        _optimizer_to(cost_opt, device)
        stats.update({key: list(values) for key, values in saved["stats"].items()})
        train_seconds = float(saved.get("train_seconds", 0.0))
        coupling_seconds = float(saved.get("coupling_seconds", 0.0))
        generators = saved.get("generators", {})
        if isinstance(generators, dict):
            stream.generator.set_state(generators["stream"])
            stream.pool_generator.set_state(generators["pool"])
            rng.noise.set_state(generators["noise"])
            rng.time.set_state(generators["time"])
            rng.pair.set_state(generators["pair"])
            generator.set_state(generators["sample"])
        log.line(f"[{label}] resumed at step {start}")
    log_every = max(1, int(steps) // 10)
    segment_started = time.perf_counter()
    for step in range(int(start), int(steps)):
        x1 = stream.next()
        x0 = rng.randn_like(x1)
        coupling_started = time.perf_counter()
        if step < warmup:
            x1_train = x1
        else:
            error = _mac_cost(ema_couple.model, x0, x1)
            if arm.endswith("_control"):
                permutation = torch.randperm(error.numel(), generator=generator, device=device)
                error = error.flatten()[permutation].reshape_as(error)
            error = ((error - error.mean()) / error.std().clamp_min(1e-6)).float()
            matrix = cost(x0, x1)
            plan, sinkhorn_error, sinkhorn_iters = _sinkhorn_grad(matrix, args.mac_reg_rel, args.cost_iters)
            cost_loss = (plan * error).sum() + penalty * cost.penalty()
            cost_opt.zero_grad(set_to_none=True)
            cost_loss.backward()
            cost_opt.step()
            if step == warmup and float(cost.drift()) == 0.0:
                raise RuntimeError("learned cost did not move after its first step; the plan is not differentiable")
            with torch.no_grad():
                columns = torch.multinomial(plan.detach(), 1, generator=generator).squeeze(1)
                stats["plan_entropy"].append(float(
                    -(plan.detach() * torch.log(plan.detach().clamp_min(1e-12))).sum() / math.log(args.batch ** 2)))
                stats["drift"].append(cost.drift())
                stats["pair_distinct"].append(float(torch.unique(columns).numel()) / float(args.batch))
                stats["sinkhorn_error"].append(float(sinkhorn_error))
                stats["sinkhorn_iters"].append(float(sinkhorn_iters))
                stats["top1"].append(float(plan.detach().max(1).values.mean()) * float(args.batch))
            x1_train = x1[columns]
        _step(model, optimiser, x0, x1_train, rng, args.bf16)
        ema_eval.update()
        ema_couple.update()
        coupling_seconds += time.perf_counter() - coupling_started
        if (step + 1) % log_every == 0:
            extra = ""
            if stats.get("drift"):
                extra = (f" | entropy {stats['plan_entropy'][-1]:.3f} drift {stats['drift'][-1]:.3f} "
                         f"distinct {stats['pair_distinct'][-1]:.3f}")
            log.line(f"[{label}] step {step + 1}/{steps} {time.perf_counter() - segment_started:.0f}s{extra}")
        if not args.smoke and not args.profile_steps and (step + 1) % args.save_every == 0:
            train_seconds += time.perf_counter() - segment_started
            segment_started = time.perf_counter()
            _save_state(state_path, {
                "step": step + 1, "model": model.state_dict(), "optimiser": optimiser.state_dict(),
                "ema_eval": ema_eval.model.state_dict(), "ema_eval_updates": ema_eval.updates,
                "ema_couple": ema_couple.model.state_dict(), "ema_couple_updates": ema_couple.updates,
                "cost": cost.state_dict(), "cost_optimiser": cost_opt.state_dict(),
                "stats": {key: list(values) for key, values in stats.items()},
                "train_seconds": train_seconds, "coupling_seconds": coupling_seconds,
                "generators": {"stream": stream.generator.get_state(), "pool": stream.pool_generator.get_state(),
                               "noise": rng.noise.get_state(), "time": rng.time.get_state(),
                               "pair": rng.pair.get_state(), "sample": generator.get_state()},
            })
    train_seconds += time.perf_counter() - segment_started
    metrics = {"train_seconds": train_seconds, "coupling_seconds": coupling_seconds,
               "extra_forward_evals": 2.0, "penalty": float(penalty), "warmup_steps": float(warmup),
               "cost_lr": float(args.cost_lr), "cost_iters": float(args.cost_iters),
               "peak_gpu_allocated_gib": float(torch.cuda.max_memory_allocated() / 2**30)
               if device.startswith("cuda") else 0.0,
               "peak_gpu_reserved_gib": float(torch.cuda.max_memory_reserved() / 2**30)
               if device.startswith("cuda") else 0.0,
               **{f"plan_{key}": float(np.mean(values)) for key, values in stats.items() if values}}
    if not args.smoke and not args.profile_steps:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ema_eval": ema_eval.model.state_dict(), "cost": cost.state_dict(),
                    "metrics": metrics, "step": int(steps), "arm": arm, "seed": int(seed),
                    "penalty": float(penalty)}, checkpoint)
        state_path.unlink(missing_ok=True)
    return ema_eval.model, metrics


def _config(arm: str, seed: int, penalty: float, args: argparse.Namespace, nfe: int) -> dict[str, object]:
    """EN: config snapshot for one record. CN: 单条记录的配置快照。"""
    return {"stage": "cifar_learned", "arm": arm, "cost": _base_arm(arm), "penalty": float(penalty),
            "seed": int(seed), "steps": args.steps, "batch": args.batch, "pool": args.batch, "nfe": int(nfe),
            "dim": args.dim, "depth": args.depth, "cost_iters": args.cost_iters, "cost_lr": args.cost_lr,
            "mac_reg_rel": args.mac_reg_rel, "warmup": args.warmup, "ema_couple": args.ema_couple,
            "ema_eval": args.ema_eval, "tf32": not args.no_tf32, "bf16": args.bf16,
            "eval_weights": "ema", "commit": _commit()}


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="CIFAR-10 learned-cost battery")
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--penalties", type=float, nargs="+", default=list(PENALTIES))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--fid-samples", type=int, default=10_000)
    parser.add_argument("--nfe", type=int, nargs="+", default=[2, 4, 8, 32])
    parser.add_argument("--mac-reg-rel", type=float, default=0.1)
    parser.add_argument("--cost-iters", type=int, default=100)
    parser.add_argument("--cost-lr", type=float, default=1e-3)
    parser.add_argument("--warmup", type=int, default=None, help="independent warm-up steps (default: one epoch)")
    parser.add_argument("--ema-couple", type=float, default=0.999)
    parser.add_argument("--ema-eval", type=float, default=0.9999)
    parser.add_argument("--save-every", type=int, default=2_000)
    parser.add_argument("--no-tf32", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=0, help="time K steps per arm, no FID, no records")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--tag", default="cifar_learned")
    args = parser.parse_args(argv)
    if args.smoke:
        args.steps, args.batch = 4, 8
        args.dim, args.depth = 32, 1
        args.seeds, args.fid_samples, args.nfe = [0], 0, [1]
        args.cost_iters, args.warmup, args.save_every = 5, 1, 2
        args.tag = f"{args.tag}_smoke"
    for arm in args.arms:
        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not args.no_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    profile = args.profile_steps > 0
    evaluate = not (args.smoke or profile)
    steps = args.profile_steps if profile else args.steps
    images, _ = _load_uint8()
    inception = _Inception(device) if evaluate else None
    reference = _fid_reference(device, log, inception) if evaluate else None
    records: list[RunRecord] = []
    for arm in args.arms:
        for penalty in args.penalties:
            for seed in args.seeds:
                model, metrics = _train(arm, int(seed), float(penalty), args, images, device, log, steps, out_dir)
                if args.smoke:
                    log.line(f"[smoke] {arm} p{penalty:g} s{seed}: {metrics['train_seconds']:.1f}s, "
                             f"peak {metrics['peak_gpu_allocated_gib']:.2f} GiB")
                    continue
                if profile:
                    log.line(f"[profile] {arm} p{penalty:g} s{seed}: {metrics['train_seconds']:.1f}s total, "
                             f"peak {metrics['peak_gpu_allocated_gib']:.2f} GiB allocated")
                    continue
                if not evaluate:
                    continue
                assert inception is not None and reference is not None
                straightness = _straightness(model, count=min(256, max(8, args.batch)), device=device, seed=seed + 1)
                metrics = {**metrics, "straightness": straightness,
                           "fid_floor_real": float(reference["floor_real"]),
                           "fid_floor_test": float(reference["floor_test"])}
                reference_stats = (reference["mu"], reference["sigma"])
                for nfe in args.nfe:
                    generated = _sample(model, count=args.fid_samples, nfe=int(nfe), device=device, seed=seed + 2)
                    value = _frechet(inception.statistics(_quantise(generated)), reference_stats)
                    log.line(f"[fid] {arm} p{penalty:g} s{seed} NFE {nfe}: {value:.2f}")
                    records.append(RunRecord(study="flow_matching_headroom_cifar_learned", geometry="cifar10",
                                             arm=arm, k=3, m=args.batch, draw=int(seed),
                                             metrics={**metrics, "fid": value},
                                             config=_config(arm, int(seed), float(penalty), args, int(nfe)),
                                             extra={}))
                records.append(RunRecord(study="flow_matching_headroom_cifar_learned", geometry="cifar10",
                                         arm=arm, k=3, m=args.batch, draw=int(seed), metrics=metrics,
                                         config=_config(arm, int(seed), float(penalty), args, 0), extra={}))
                write_records(out_dir / "records.json", records,
                              provenance={"question": "does a learned metric cost improve CIFAR-10 few-step coupling?",
                                          "costs": list(args.arms), "penalties": list(args.penalties),
                                          "note": "plan-weighted MAC-error cost learning, not inverse-OT regret; "
                                                  "every cost starts at squared Euclidean",
                                          "commit": _commit()})
    if profile:
        log.line("[profile] done")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
