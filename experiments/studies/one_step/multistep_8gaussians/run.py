"""
EN: **Multi-step composition of a pure IntermediateMultiDrift model on 8-Gaussians.**

    Trains one `IntermediateMultiDrift` model (no pMF term) on 8-Gaussians and evaluates the
    same EMA model with 1, 2, 4, 8 and 16 steps by composing F_theta on a decreasing time grid.
    The grid keeps intermediate times at or above the training min_time 0.1 and ends with a
    final jump to 0. Also probes the intermediate marginals for the 8-step grid.

CN: **8-Gaussians 上纯 IntermediateMultiDrift 模型的多步组合。** 训练一个不含 pMF 项的
    `IntermediateMultiDrift` 模型，并在同一条递减时间网格上把 F_theta 组合 1、2、4、8、16 步。
    网格的中间时间保持在训练 min_time=0.1 以上，最后一步跳到 0；另外检查 8 步网格的中间边际。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.multistep_8gaussians.run
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.records import RunLog, RunRecord, write_records
from flow_matching.config import (
    DatasetSpec,
    LaplacianDriftConfig,
    MeanFlowDriftConfig,
    MeanFlowTrainerConfig,
    ModelConfig,
    TimeSamplerConfig,
)
from flow_matching.contracts import MeanFlowModel, TrainStats
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_mean_flow_model, flow_map
from flow_matching.trainers import MeanFlowTrainer
from flow_matching.trainers.base import module_dtype

OUT: Path = Path("experiments/out/one_step/multistep_8gaussians")
TARGET: str = "eight_gaussians"
STEPS: int = 5_000
SEED: int = 0
BATCH: int = 256
HIDDEN: int = 128
DEPTH: int = 3
TIME_FEATURES: int = 4
LR: float = 1e-3
EVAL_SAMPLES: int = 4096
PROJECTIONS: int = 256
DRIFT_BATCH: int = 256
DRIFT_GROUP: int = 128
DRIFT_POSITIVES: int = 128
K_VALUES: tuple[int, ...] = (1, 2, 4, 8, 16)
MARGINAL_K: int = 8


class _LogHook:
    """Forward training statistics to the study log."""

    def __init__(self, log: RunLog) -> None:
        self.log = log

    def __call__(self, stats: TrainStats) -> None:
        extra = stats.extra
        self.log.line(
            f"step {stats.step}: drift {float(extra.get('drift_loss', stats.loss)):.5e} "
            f"norm {float(extra.get('drift_norm', float('nan'))):.4e} "
            f"grad {stats.grad_norm:.3e}"
        )


def _time_grid(steps: int) -> tuple[float, ...]:
    """EN: decreasing grid from 1 to 0 with intermediate times >= 0.1.
    CN: 从 1 到 0 的递减网格，中间时间不小于 0.1。"""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if steps == 1:
        return (1.0, 0.0)
    times = [1.0 - 0.9 * index / float(steps) for index in range(steps)]
    return (*times, 0.0)


@torch.no_grad()
def _compose(
    model: MeanFlowModel,
    epsilon: torch.Tensor,
    grid: tuple[float, ...],
) -> list[torch.Tensor]:
    """EN: compose F_theta along `grid`, returning the state at every grid point.
    CN: 沿 `grid` 组合 F_theta，返回每个网格点的状态。"""
    dtype = epsilon.dtype
    device = epsilon.device
    count = epsilon.shape[0]
    states = [epsilon]
    z = epsilon
    for index in range(len(grid) - 1):
        t_value = float(grid[index])
        r_value = float(grid[index + 1])
        t = torch.full((count,), t_value, device=device, dtype=dtype)
        r = torch.full((count,), r_value, device=device, dtype=dtype)
        z = flow_map(model, z, r, t)
        states.append(z)
    return states


def _sample_endpoint(
    model: MeanFlowModel, epsilon: torch.Tensor, steps: int
) -> torch.Tensor:
    """EN: one-step/multi-step endpoint from the same initial noise. CN: 同一初始噪声的端点。"""
    return _compose(model, epsilon, _time_grid(steps))[-1]


def _marginal_probe(
    *,
    target: np.ndarray,
    target_b: np.ndarray,
    intermediate: list[np.ndarray],
    grid: tuple[float, ...],
) -> list[dict[str, float]]:
    """EN: compare generated intermediate states with noised target samples p_t.
    CN: 将生成的中间状态与加噪目标样本 p_t 比较。"""
    energy = EnergyDistance()
    rng = np.random.default_rng(SEED + 5000)
    eps_a = rng.normal(size=target.shape)
    eps_b = rng.normal(size=target.shape)
    rows: list[dict[str, float]] = []
    for index in range(1, len(grid) - 1):
        t = float(grid[index])
        ref_a = (1.0 - t) * target + t * eps_a
        ref_b = (1.0 - t) * target_b + t * eps_b
        generated = intermediate[index]
        rows.append(
            {
                "t": t,
                "energy": float(energy(generated, ref_a)),
                "energy_floor": float(energy(ref_a, ref_b)),
            }
        )
    return rows


def _main() -> int:
    """EN: entry point. CN: 入口。"""
    OUT.mkdir(parents=True, exist_ok=True)
    log = RunLog(OUT / "run.log")
    try:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        dataset = build_dataset(
            DatasetSpec(
                kind=TARGET,
                dim=2,
                n_train=4096,
                n_eval=EVAL_SAMPLES,
                seed=SEED,
            )
        )
        target = np.asarray(
            dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 1000)
            ),
            dtype=np.float64,
        )
        target_b = np.asarray(
            dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 2000)
            ),
            dtype=np.float64,
        )
        floor_b = np.asarray(
            dataset.sample(
                EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 3000)
            ),
            dtype=np.float64,
        )
        model_config = ModelConfig(
            kind="mlp",
            hidden=HIDDEN,
            depth=DEPTH,
            activation="silu",
            time_features=TIME_FEATURES,
        )
        model = build_mean_flow_model(model_config, dim=2, prediction="x")
        drift = MeanFlowDriftConfig(
            weight=1.0,
            pair_mode="IntermediateMultiDrift",
            batch_size=DRIFT_BATCH,
            group_size=DRIFT_GROUP,
            positives=DRIFT_POSITIVES,
            field_config=LaplacianDriftConfig(temperatures=(0.1, 0.5)),
            sampler=TimeSamplerConfig(
                kind="uniform",
                pairing="conditional_uniform",
                off_diagonal_prob=1.0,
                min_time=0.1,
                corner_prob=0.1,
            ),
            min_gap=0.05,
            r_zero_prob=0.1,
            warmup_steps=0,
        )
        config = MeanFlowTrainerConfig(
            batch_size=BATCH,
            lr=LR,
            log_every=250,
            sampler=TimeSamplerConfig(
                kind="logit_normal",
                logit_mean=0.8,
                logit_std=0.8,
                pairing="conditional_uniform",
                off_diagonal_prob=0.5,
                min_time=0.05,
            ),
            pmf_weight=0.0,
            grad_clip=0.0,
            prediction="x",
            drift=drift,
        )
        trainer = MeanFlowTrainer(model, config, device="cpu")
        started = time.perf_counter()
        result = trainer.fit(
            dataset,
            None,
            steps=STEPS,
            seed=SEED,
            batch_size=BATCH,
            device="cpu",
            hooks=(_LogHook(log),),
        )
        train_seconds = time.perf_counter() - started
        log.line(
            f"trained IntermediateMultiDrift: final drift {result.final_loss:.5e}, "
            f"{train_seconds:.1f}s"
        )
        trainer.save(OUT / "checkpoint_IntermediateMultiDrift")
        ema_model = trainer.ema.model
        if not isinstance(ema_model, MeanFlowModel):
            raise TypeError("EMA model does not satisfy MeanFlowModel")
        ema_model.eval()
        dtype = module_dtype(ema_model)
        generator = torch.Generator(device=trainer.device).manual_seed(SEED + 7)
        epsilon = torch.randn(
            (EVAL_SAMPLES, 2),
            generator=generator,
            device=trainer.device,
            dtype=dtype,
        )
        energy = EnergyDistance()
        sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
        records: list[RunRecord] = []
        endpoints: dict[int, np.ndarray] = {}
        for k in K_VALUES:
            grid = _time_grid(k)
            states = _compose(ema_model, epsilon, grid)
            endpoint = states[-1].detach().cpu().numpy().astype(np.float64)
            endpoints[k] = endpoint
            metrics = {
                "energy_ema": float(energy(endpoint, target)),
                "energy_floor": float(energy(target_b, floor_b)),
                "sliced_w2_ema": float(sliced(endpoint, target)),
                "sliced_w2_floor": float(sliced(target_b, floor_b)),
                "train_seconds": float(train_seconds),
            }
            log.line(
                f"K={k} grid={tuple(round(v, 4) for v in grid)}: "
                f"energy {metrics['energy_ema']:.5f} (floor {metrics['energy_floor']:.5f}), "
                f"sliced W2 {metrics['sliced_w2_ema']:.5f} "
                f"(floor {metrics['sliced_w2_floor']:.5f})"
            )
            records.append(
                RunRecord(
                    study="one_step_multistep_8gaussians",
                    geometry=TARGET,
                    arm=f"K{k}",
                    k=2,
                    m=BATCH,
                    draw=SEED,
                    metrics=metrics,
                    config={
                        "dataset": asdict(dataset.spec),
                        "model": asdict(model_config),
                        "trainer": asdict(config),
                        "steps": STEPS,
                        "eval_samples": EVAL_SAMPLES,
                        "seed": SEED,
                        "grid": list(grid),
                    },
                )
            )
        marginal_grid = _time_grid(MARGINAL_K)
        marginal_states = _compose(ema_model, epsilon, marginal_grid)
        marginals = _marginal_probe(
            target=target,
            target_b=target_b,
            intermediate=[
                state.detach().cpu().numpy().astype(np.float64)
                for state in marginal_states
            ],
            grid=marginal_grid,
        )
        np.savez(
            OUT / "multistep_samples.npz",
            target=target.astype(np.float32),
            eps=epsilon.detach().cpu().numpy().astype(np.float32),
            **{f"K{k}": value.astype(np.float32) for k, value in endpoints.items()},
        )
        (OUT / "intermediate_marginals.json").write_text(
            json.dumps(
                {
                    "K": MARGINAL_K,
                    "grid": list(marginal_grid),
                    "rows": marginals,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        write_records(
            OUT / "records.json",
            records,
            provenance={
                "question": "does composing IntermediateMultiDrift maps improve 8-Gaussians samples?",
                "method": (
                    "one IntermediateMultiDrift model trained without pMF; EMA model composed "
                    "on decreasing grids of K steps"
                ),
                "evaluation": (
                    "ambient energy distance and sliced W2 with target-to-target floors; "
                    "intermediate marginal energy for the K=8 grid"
                ),
                "caveat": (
                    "one seed and 5k steps; the loss only matches marginals, not a flow cocycle"
                ),
            },
        )
        log.line(f"saved {OUT / 'records.json'}")
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(_main())
