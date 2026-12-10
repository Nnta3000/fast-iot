"""Hydra adapter for the canonical config dataclasses.

CN: `config.py` 是唯一的 schema；本模块只注册、组合并转换。没有第二套 Hydra-only 配置类。
EN: `config.py` is the only schema; this module only registers, composes and converts. There is
no second set of Hydra-only config classes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence, cast

from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from .config import (
    Arm,
    CouplingConfig,
    ExperimentSpec,
    MetricConfig,
    ModelConfig,
    TrainerConfig,
)
from .contracts import DatasetSpec

CONF_DIR = Path(__file__).resolve().parent / "conf"
_REGISTERED = False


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
        ("fm/trainer", TrainerConfig),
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
        arm = cast(Mapping[str, object], item)
        dataset_raw = arm.get("dataset")
        if not isinstance(dataset_raw, Mapping):
            raise TypeError("each arm needs a `dataset` mapping")
        metrics_raw = arm.get("metrics", [{}])
        if not isinstance(metrics_raw, list):
            raise TypeError("arm metrics must be a list")
        overrides_raw = arm.get("overrides", {})
        if not isinstance(overrides_raw, Mapping):
            raise TypeError("arm overrides must be a mapping")
        arms.append(
            Arm(
                name=str(arm["name"]),
                dataset=DatasetSpec(**dict(dataset_raw)),
                model=ModelConfig(**dict(cast(Mapping[str, object], arm.get("model", {})))),  # type: ignore[arg-type]
                coupling=CouplingConfig(**dict(cast(Mapping[str, object], arm.get("coupling", {})))),  # type: ignore[arg-type]
                trainer=TrainerConfig(**dict(cast(Mapping[str, object], arm.get("trainer", {})))),  # type: ignore[arg-type]
                metrics=tuple(
                    MetricConfig(**dict(cast(Mapping[str, object], metric)))  # type: ignore[arg-type]
                    for metric in metrics_raw
                ),
                overrides={str(key): str(value) for key, value in overrides_raw.items()},
            )
        )
    seeds_raw = raw.get("seeds", [0])
    if not isinstance(seeds_raw, list):
        raise TypeError("experiment seeds must be a list")
    return ExperimentSpec(
        name=str(raw["name"]),
        arms=tuple(arms),
        seeds=tuple(int(cast(str | int, seed)) for seed in seeds_raw),
        steps=int(cast(str | int, raw.get("steps", 10_000))),
        out_root=Path(str(raw.get("out_root", "experiments/out/flow_matching"))),
        device=str(raw.get("device", "auto")),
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
