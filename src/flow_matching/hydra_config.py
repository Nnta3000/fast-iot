"""Hydra adapter for the canonical config dataclasses.

CN: `config.py` 是唯一的 schema；本模块只注册、组合并转换。没有第二套 Hydra-only 配置类。
EN: `config.py` is the only schema; this module only registers, composes and converts. There is
no second set of Hydra-only config classes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from .config import (
    Arm,
    CFMTrainerConfig,
    CouplingConfig,
    DriftTrainerConfig,
    FieldConfig,
    FlowMatchingTrainerConfig,
    ExperimentSpec,
    GaussianDriftConfig,
    LaplacianDriftConfig,
    LearnedCostTrainerConfig,
    MeanFlowDriftConfig,
    MeanFlowTrainerConfig,
    TimeSamplerConfig,
    MetricConfig,
    ModelConfig,
    TrainerConfig,
    WeightedCFMTrainerConfig,
)
from .contracts import DatasetSpec

CONF_DIR = Path(__file__).resolve().parent / "conf"
_REGISTERED = False


def _as_int(value: object, *, name: str) -> int:
    """Validate a loader value as an int; no string/number coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _as_str(value: object, *, name: str) -> str:
    """Validate a loader value as a str."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _as_path(value: object, *, name: str) -> Path:
    """Convert a loader path string to Path, once, at the boundary."""
    if not isinstance(value, (str, Path)):
        raise TypeError(f"{name} must be a str or Path, got {type(value).__name__}")
    return Path(value)


def _as_mapping(value: object, *, name: str) -> Mapping[str, object]:
    """Validate a loader value as a string-keyed mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    result: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be strings, got {type(key).__name__}")
        result[key] = item
    return result


def _field_config_from_raw(value: object) -> FieldConfig:
    """Build a frozen field config from a Hydra/YAML mapping."""
    if isinstance(value, FieldConfig):
        return value
    raw = _as_mapping(value, name="trainer.field_config")
    values = dict(raw)
    temperatures = values.get("temperatures")
    if isinstance(temperatures, list):
        values["temperatures"] = tuple(temperatures)
    kind = values.get("kind", "laplacian")
    if kind == "laplacian":
        return LaplacianDriftConfig(**values)  # type: ignore[arg-type]
    if kind == "gaussian":
        return GaussianDriftConfig(**values)  # type: ignore[arg-type]
    raise ValueError(f"unknown field kind {kind!r}")


def _time_sampler_from_raw(value: object) -> TimeSamplerConfig:
    """Build a frozen time-sampler config from a Hydra/YAML mapping."""
    if isinstance(value, TimeSamplerConfig):
        return value
    raw = _as_mapping(value, name="trainer.sampler")
    return TimeSamplerConfig(**dict(raw))  # type: ignore[arg-type]


def _mean_flow_drift_from_raw(value: object) -> MeanFlowDriftConfig:
    """Build a frozen MeanFlow drift config from a Hydra/YAML mapping."""
    if isinstance(value, MeanFlowDriftConfig):
        return value
    raw = _as_mapping(value, name="trainer.drift")
    values = dict(raw)
    field_raw = values.get("field_config")
    if field_raw is not None:
        values["field_config"] = _field_config_from_raw(field_raw)
    sampler_raw = values.get("sampler")
    if sampler_raw is not None:
        values["sampler"] = _time_sampler_from_raw(sampler_raw)
    return MeanFlowDriftConfig(**values)  # type: ignore[arg-type]


def _trainer_from_raw(raw: Mapping[str, object]) -> TrainerConfig:
    """Build the concrete trainer config selected by `kind`."""
    values = dict(raw)
    nfe = values.get("nfe")
    if isinstance(nfe, list):
        values["nfe"] = tuple(nfe)
    kind = values.get("kind", "cfm")
    if kind == "cfm":
        return CFMTrainerConfig(**values)  # type: ignore[arg-type]
    if kind == "flow_matching":
        return FlowMatchingTrainerConfig(**values)  # type: ignore[arg-type]
    if kind == "drift":
        field_raw = values.get("field_config")
        if field_raw is not None:
            values["field_config"] = _field_config_from_raw(field_raw)
        return DriftTrainerConfig(**values)  # type: ignore[arg-type]
    if kind == "mean_flow":
        sampler_raw = values.get("sampler")
        if sampler_raw is not None:
            values["sampler"] = _time_sampler_from_raw(sampler_raw)
        drift_raw = values.get("drift")
        if drift_raw is not None:
            values["drift"] = _mean_flow_drift_from_raw(drift_raw)
        return MeanFlowTrainerConfig(**values)  # type: ignore[arg-type]
    if kind == "weighted_cfm":
        return WeightedCFMTrainerConfig(**values)  # type: ignore[arg-type]
    if kind == "learned_cost":
        return LearnedCostTrainerConfig(**values)  # type: ignore[arg-type]
    raise ValueError(f"unknown trainer kind {kind!r}")


def register_configs() -> None:
    """Register the canonical dataclasses as Hydra structured schemas once."""
    global _REGISTERED
    if _REGISTERED:
        return
    store = ConfigStore.instance()
    for name, node in (
        ("fm/dataset", DatasetSpec),
        ("fm/model", ModelConfig),
        ("fm/coupling", CouplingConfig),
        ("fm/trainer", FlowMatchingTrainerConfig),
        ("fm/metric", MetricConfig),
        ("fm/arm", Arm),
        ("fm/experiment", ExperimentSpec),
    ):
        store.store(name=name, node=node)
    _REGISTERED = True


def _to_experiment(config: DictConfig | Mapping[str, object]) -> ExperimentSpec:
    """Convert a composed config to `ExperimentSpec` using the canonical dataclasses.

    CN: OmegaConf 会把冻结 dataclass 的节点设为只读，因此这里只做一次显式转换；
        字段定义仍然只在 `config.py`。
    EN: OmegaConf makes frozen-dataclass nodes read-only, so this is an explicit conversion;
        the field definitions still live only in `config.py`.
    """
    raw = OmegaConf.to_container(config, resolve=True) if isinstance(config, DictConfig) else dict(config)
    if not isinstance(raw, dict):
        raise TypeError("experiment config must resolve to a mapping")
    raw_arms = raw.get("arms")
    if not isinstance(raw_arms, list):
        raise TypeError("experiment config must have an `arms` list")
    arms = []
    for item in raw_arms:
        if not isinstance(item, Mapping):
            raise TypeError("each arm must be a mapping")
        arm = _as_mapping(item, name="arm")
        dataset_raw = _as_mapping(arm.get("dataset"), name="arm.dataset")
        model_raw = _as_mapping(arm.get("model", {}), name="arm.model")
        coupling_value = arm.get("coupling")
        coupling = None if coupling_value is None else CouplingConfig(**dict(_as_mapping(coupling_value, name="arm.coupling")))  # type: ignore[arg-type]
        trainer_raw = _as_mapping(arm.get("trainer", {}), name="arm.trainer")
        metrics_raw = arm.get("metrics", [{}])
        if not isinstance(metrics_raw, list):
            raise TypeError("arm metrics must be a list")
        overrides_raw = _as_mapping(arm.get("overrides", {}), name="arm.overrides")
        arms.append(
            Arm(
                name=_as_str(arm["name"], name="arm.name"),
                dataset=DatasetSpec(**dict(dataset_raw)),  # type: ignore[arg-type]
                model=ModelConfig(**dict(model_raw)),  # type: ignore[arg-type]
                coupling=coupling,
                trainer=_trainer_from_raw(trainer_raw),
                metrics=tuple(MetricConfig(**dict(_as_mapping(metric, name="metric"))) for metric in metrics_raw),  # type: ignore[arg-type]
                overrides={key: _as_str(value, name="override") for key, value in overrides_raw.items()},
            )
        )
    seeds_raw = raw.get("seeds", [0])
    if not isinstance(seeds_raw, list):
        raise TypeError("experiment seeds must be a list")
    return ExperimentSpec(
        name=_as_str(raw["name"], name="experiment.name"),
        arms=tuple(arms),
        seeds=tuple(_as_int(seed, name="seed") for seed in seeds_raw),
        steps=_as_int(raw.get("steps", 10_000), name="steps"),
        out_root=_as_path(raw.get("out_root", "experiments/out/flow_matching"), name="out_root"),
        device=_as_str(raw.get("device", "auto"), name="device"),
        resume=bool(raw.get("resume", False)),
        dry_run=bool(raw.get("dry_run", False)),
    )


def load_experiment(config_name: str = "experiment", overrides: Sequence[str] = ()) -> ExperimentSpec:
    """Compose a Hydra config and convert it to the runtime `ExperimentSpec`.

    CN: `overrides` 使用 Hydra CLI 语法，例如 `["arms.0.coupling.lam=0.2"]`。
    EN: `overrides` use Hydra CLI syntax, e.g. `["arms.0.coupling.lam=0.2"]`.
    """
    register_configs()
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        config = compose(config_name=config_name, overrides=list(overrides))
    return _to_experiment(config)
