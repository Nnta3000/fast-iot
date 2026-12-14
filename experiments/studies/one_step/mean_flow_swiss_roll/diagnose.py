"""
EN: **Localise the pMF failure on the Swiss-roll D=512 model.**

    Trains the same x-prediction model as `run.py`, then:
    1. integrates the learned `u(z,t,t)` velocity with Euler at several step counts;
    2. measures how much training mass sits near the inference corner `(r=0,t=1)`.

    The Euler run is the key localisation: if `r=t` Euler reproduces the roll, the velocity model
    is usable and the mean-flow interval term/sampler is the remaining suspect. If it does not,
    the failure is earlier (model/budget).

CN: **定位 Swiss-roll D=512 上的 pMF 失败。** 训练与 `run.py` 相同的 x-prediction 模型，然后：
    1. 用不同 Euler 步数积分学到的 `u(z,t,t)` 速度场；
    2. 测量训练样本落在推理角点 `(r=0,t=1)` 附近的概率。

    Euler 是关键的定位：如果 `r=t` Euler 能重现流形，速度模型可用，剩余嫌疑在 mean-flow 区间项/采样器；
    若不能，问题更早（模型/预算）。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.diagnose
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from flow_matching.config import DatasetSpec, MeanFlowTrainerConfig, ModelConfig
from flow_matching.contracts import Dataset
from flow_matching.data import build_dataset
from flow_matching.metrics import EnergyDistance, SlicedW2
from flow_matching.models import build_mean_flow_model
from flow_matching.trainers import MeanFlowTrainer
from flow_matching.trainers.base import module_dtype
from flow_matching.trainers.mean_flow import sample_mean_flow_times

from .run import (
    BATCH,
    DEPTH,
    EVAL_SAMPLES,
    HIDDEN,
    LR,
    OUT,
    PROJECTIONS,
    SEED,
    STEPS,
    TIME_FEATURES,
    _residual,
    _subspace,
)

D: int = 512
EULER_STEPS: tuple[int, ...] = (1, 2, 5, 10, 50)
COVERAGE_SAMPLES: int = 200_000


def _make_dataset() -> Dataset:
    """EN: the same D=512 target as the study. CN: 与研究相同的 D=512 目标。"""
    return build_dataset(
        DatasetSpec(kind="swiss_roll", dim=D, n_train=4096, n_eval=EVAL_SAMPLES, seed=SEED)
    )


def _train_x_model(dataset: Dataset) -> MeanFlowTrainer:
    """EN: train the same x-prediction model as the study. CN: 训练与研究相同的 x-prediction 模型。"""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = build_mean_flow_model(
        ModelConfig(
            kind="mlp",
            hidden=HIDDEN,
            depth=DEPTH,
            activation="relu",
            time_features=TIME_FEATURES,
        ),
        dim=D,
        prediction="x",
    )
    config = MeanFlowTrainerConfig(
        batch_size=BATCH,
        lr=LR,
        log_every=1000,
        t_std=0.8,
        r_equal_prob=0.5,
        min_time=0.05,
        prediction="x",
    )
    trainer = MeanFlowTrainer(model, config, device="cpu")
    started = time.perf_counter()
    result = trainer.fit(
        dataset, None, steps=STEPS, seed=SEED, batch_size=BATCH, device="cpu"
    )
    print(f"trained D=512 x in {time.perf_counter() - started:.1f}s, loss {result.final_loss:.5f}")
    trainer.save(OUT / "checkpoint_D512_x")
    return trainer


@torch.no_grad()
def _euler_sample(
    model: nn.Module,
    *,
    n: int,
    steps: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Integrate the r=t velocity `u(z,t,t)` from t=1 to t=0 with Euler."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    dtype = module_dtype(model)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    z = torch.randn((int(n), D), generator=generator, device=device, dtype=dtype)
    model.eval()
    dt = 1.0 / float(steps)
    for index in range(steps):
        value = 1.0 - index / float(steps)
        t = torch.full((int(n),), value, device=device, dtype=dtype)
        prediction = model(z, t, t)
        u = (z - prediction) / t[:, None]
        z = z - dt * u
    return z.cpu().numpy()


def _coverage(
    config: MeanFlowTrainerConfig, generator: torch.Generator
) -> dict[str, dict[str, float]]:
    """Training-pair mass near the inference corner and a uniform-mixture comparison."""
    device = torch.device("cpu")
    dtype = torch.float32
    t, r = sample_mean_flow_times(
        COVERAGE_SAMPLES, config=config, generator=generator, device=device, dtype=dtype
    )
    current = {
        "t_gt_0.95": float((t > 0.95).to(dtype).mean()),
        "t_gt_0.99": float((t > 0.99).to(dtype).mean()),
        "r_lt_0.05": float((r < 0.05).to(dtype).mean()),
        "r_eq_t": float((r == t).to(dtype).mean()),
        "corner_t_gt_0.95_r_lt_0.05": float(((t > 0.95) & (r < 0.05)).to(dtype).mean()),
        "t_mean": float(t.mean()),
        "r_mean": float(r.mean()),
    }
    # A 10% uniform-mixture sampler, as the paper describes for longer training.
    uniform_mask = torch.rand(
        COVERAGE_SAMPLES, generator=generator, device=device, dtype=dtype
    ) < 0.1
    t_uniform = torch.rand(
        COVERAGE_SAMPLES, generator=generator, device=device, dtype=dtype
    )
    t_mix = torch.where(uniform_mask, t_uniform, t)
    equal = torch.rand(
        COVERAGE_SAMPLES, generator=generator, device=device, dtype=dtype
    ) < config.r_equal_prob
    r_mix = t_mix * torch.rand(
        COVERAGE_SAMPLES, generator=generator, device=device, dtype=dtype
    )
    r_mix = torch.where(equal, t_mix, r_mix)
    mixture = {
        "t_gt_0.95": float((t_mix > 0.95).to(dtype).mean()),
        "t_gt_0.99": float((t_mix > 0.99).to(dtype).mean()),
        "corner_t_gt_0.95_r_lt_0.05": float(
            ((t_mix > 0.95) & (r_mix < 0.05)).to(dtype).mean()
        ),
        "t_mean": float(t_mix.mean()),
    }
    return {"current": current, "uniform_10pct": mixture}


def main() -> int:
    """EN: entry point. CN: 入口。"""
    OUT.mkdir(parents=True, exist_ok=True)
    dataset = _make_dataset()
    target = np.asarray(
        dataset.sample(EVAL_SAMPLES, split="eval", rng=np.random.default_rng(SEED + 1000)),
        dtype=np.float64,
    )
    target_mean, target_basis = _subspace(target)
    trainer = _train_x_model(dataset)
    model = trainer.ema.model
    energy = EnergyDistance()
    sliced = SlicedW2(projections=PROJECTIONS, seed=SEED + 7)
    samples: dict[str, np.ndarray] = {}
    euler: dict[int, dict[str, float]] = {}
    for steps in EULER_STEPS:
        generated = np.asarray(
            _euler_sample(model, n=EVAL_SAMPLES, steps=steps, seed=SEED + 7, device=trainer.device),
            dtype=np.float64,
        )
        samples[str(steps)] = generated
        euler[steps] = {
            "energy": float(energy(generated, target)),
            "sliced_w2": float(sliced(generated, target)),
            "residual": _residual(generated, mean=target_mean, basis=target_basis),
        }
        print(
            f"Euler {steps:2d}: energy {euler[steps]['energy']:.5f} "
            f"sw2 {euler[steps]['sliced_w2']:.5f} residual {euler[steps]['residual']:.3e}"
        )
    config = trainer.config
    coverage = _coverage(
        config, torch.Generator().manual_seed(SEED + 9)
    )
    np.savez(OUT / "diagnose_D512_samples.npz", target=target, **samples)
    payload = {
        "dim": D,
        "steps": STEPS,
        "euler": euler,
        "coverage": coverage,
    }
    path = OUT / "diagnose_D512.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
