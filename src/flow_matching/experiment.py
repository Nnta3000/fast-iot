"""Composition root for flow-matching experiments.

CN: 实验层是唯一知道“臂、种子、输出目录、指标”的地方；组件只按合同工作。
EN: The experiment layer is the only place that knows about arms, seeds, output paths and
metrics. Components only satisfy their contracts.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import (
    Arm,
    DriftTrainerConfig,
    ExperimentSpec,
    MeanFlowTrainerConfig,
    MetricConfig,
)
from .contracts import Coupling, Dataset, Metric, Trainer
from .logging import RunLogger


def _build_dataset(arm: Arm) -> Dataset:
    from .data import build_dataset

    return build_dataset(arm.dataset)


def _build_model(arm: Arm) -> object:
    from .models import build_generator, build_mean_flow_model, build_model

    if isinstance(arm.trainer, DriftTrainerConfig):
        return build_generator(arm.model, dim=arm.dataset.dim)
    if isinstance(arm.trainer, MeanFlowTrainerConfig):
        return build_mean_flow_model(
            arm.model,
            dim=arm.dataset.dim,
            prediction=arm.trainer.prediction,
        )
    return build_model(arm.model, dim=arm.dataset.dim)


def _build_coupling(arm: Arm, *, device: str) -> Coupling | None:
    from .couplings import build_coupling

    if arm.coupling is None:
        return None
    return build_coupling(arm.coupling, device=device)


def _build_trainer(arm: Arm, model: object, *, device: str) -> Trainer:
    from .trainers import build_trainer

    return build_trainer(arm.trainer, model, device=device)  # type: ignore[arg-type]


def _build_metrics(configs: Sequence[MetricConfig]) -> list[tuple[MetricConfig, Metric]]:
    from .metrics import Straightness, build_metric

    metrics: list[tuple[MetricConfig, Metric]] = []
    for config in configs:
        metric = build_metric(config)
        if isinstance(metric, Straightness):
            raise TypeError(
                "straightness is a model diagnostic, not an array metric; "
                "call it explicitly from the study"
            )
        metrics.append((config, metric))
    return metrics


def _config_dict(spec: ExperimentSpec) -> dict[str, object]:
    return json.loads(json.dumps(dataclasses.asdict(spec), default=str))


def _evaluate(
    trainer: Trainer,
    dataset: Dataset,
    metrics: Sequence[tuple[MetricConfig, Metric]],
    *,
    seed: int,
    nfe_values: Sequence[int],
    sampler: str,
) -> dict[str, float]:
    from .trainers.base import nfe_to_steps

    references = {
        config.reference_size: dataset.sample(
            int(config.reference_size),
            split="eval",
            rng=np.random.default_rng(seed + 10_000 + index),
        )
        for index, (config, _) in enumerate(metrics)
    }
    from .trainers.drift import DriftTrainer
    from .trainers.mean_flow import MeanFlowTrainer

    values: dict[str, float] = {}
    if isinstance(trainer, (DriftTrainer, MeanFlowTrainer)):
        generated = trainer.sample(
            int(dataset.spec.n_eval), steps=1, seed=seed, sampler="one_step"
        )
        for config, metric in metrics:
            values[f"{metric.name}@nfe1"] = float(
                metric(generated, references[config.reference_size])
            )
        return values
    for nfe in nfe_values:
        generated = trainer.sample(
            int(dataset.spec.n_eval),
            steps=nfe_to_steps(int(nfe), sampler),
            seed=seed,
            sampler=sampler,  # type: ignore[arg-type]
        )
        for config, metric in metrics:
            values[f"{metric.name}@nfe{int(nfe)}"] = float(
                metric(generated, references[config.reference_size])
            )
    return values


def _valid_record(path: Path) -> bool:
    """EN: a resume marker is valid only if it is readable JSON with a metrics mapping.
    CN: resume 标记只有在是可读 JSON 且包含 metrics 映射时才有效。"""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(value, dict) and isinstance(value.get("metrics"), dict)


def run_experiment(
    spec: ExperimentSpec,
    *,
    resume: bool | None = None,
    dry_run: bool | None = None,
    tensorboard: bool = True,
) -> list[Path]:
    """Run every arm × seed and return the written `record.json` paths."""
    resume = spec.resume if resume is None else resume
    dry_run = spec.dry_run if dry_run is None else dry_run
    records: list[Path] = []
    for arm in spec.arms:
        dataset = _build_dataset(arm)
        model = _build_model(arm)
        coupling = _build_coupling(arm, device=spec.device)
        trainer = _build_trainer(arm, model, device=spec.device)
        metrics = _build_metrics(arm.metrics)

        if dry_run:
            records.append(Path())
            continue

        for seed in spec.seeds:
            run_dir = spec.out_root / spec.name / arm.name / f"seed{seed}"
            record_path = run_dir / "record.json"
            if resume and _valid_record(record_path):
                records.append(record_path)
                continue

            logger = RunLogger(
                directory=run_dir,
                config={"experiment": _config_dict(spec), "arm": arm.name, "seed": seed},
                tensorboard=tensorboard,
            )
            try:
                result = trainer.fit(
                    dataset,
                    coupling,
                    steps=spec.steps,
                    seed=seed,
                    batch_size=arm.trainer.batch_size,
                    device=spec.device,
                    hooks=(logger.log,),
                )
                trainer.save(run_dir / "checkpoints")
                nfe_values = getattr(arm.trainer, "nfe", (1,))
                sampler = getattr(arm.trainer, "sampler", "one_step")
                values = _evaluate(
                    trainer,
                    dataset,
                    metrics,
                    seed=seed,
                    nfe_values=nfe_values,
                    sampler=sampler,
                )
                records.append(
                    logger.record(values, steps=result.steps, final_loss=result.final_loss)
                )
            finally:
                logger.close()
    return records
