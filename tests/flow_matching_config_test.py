"""EN: tests for the canonical config schema and its Hydra adapter.
CN: 规范配置 schema 及其 Hydra 适配层的测试。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from flow_matching.config import (
    Arm,
    CouplingConfig,
    ExperimentSpec,
    MetricConfig,
    ModelConfig,
    TrainerConfig,
)
from flow_matching.contracts import DatasetSpec
from flow_matching.hydra_config import load_experiment
from flow_matching.trainers.base import nfe_to_steps


def _arm(name: str = "a") -> Arm:
    """EN: minimal valid arm. CN: 最小合法臂。"""
    return Arm(name=name, dataset=DatasetSpec(kind="two_moons"))


def test_experiment_spec_normalises_lists_from_hydra() -> None:
    """EN: OmegaConf gives lists; the frozen dataclass stores tuples and a Path.
    CN: OmegaConf 给出 list；冻结 dataclass 保存 tuple 与 Path。"""
    spec = ExperimentSpec(name="x", arms=[_arm()], seeds=[0, 1], out_root="out")  # type: ignore[arg-type]
    assert isinstance(spec.arms, tuple)
    assert isinstance(spec.seeds, tuple)
    assert isinstance(spec.out_root, Path)


def test_hydra_loads_the_canonical_experiment_spec() -> None:
    """EN: the adapter returns ExperimentSpec, not a Hydra-only mirror.
    CN: 适配层返回 ExperimentSpec，而不是 Hydra-only 镜像。"""
    spec = load_experiment()
    assert isinstance(spec, ExperimentSpec)
    assert isinstance(spec.arms, tuple)
    assert all(isinstance(arm, Arm) for arm in spec.arms)
    assert isinstance(spec.arms[0].metrics[0], MetricConfig)


def test_hydra_override_reaches_the_second_arm() -> None:
    """EN: a command-line override changes the arm in place.
    CN: 命令行覆盖直接修改对应臂。"""
    spec = load_experiment(overrides=["arms.1.coupling.lam=0.3"])
    assert spec.arms[1].coupling.lam == 0.3


def test_component_kinds_are_validated_early() -> None:
    """EN: unknown kinds fail at config construction, not at training time.
    CN: 未知 kind 在配置构造时失败，而不是训练时。"""
    with pytest.raises(ValueError, match="unknown model kind"):
        ModelConfig(kind="nope")
    with pytest.raises(ValueError, match="unknown coupling kind"):
        CouplingConfig(kind="nope")
    with pytest.raises(ValueError, match="unknown trainer kind"):
        TrainerConfig(kind="nope")
    with pytest.raises(ValueError, match="unknown metric kind"):
        MetricConfig(kind="nope")
    with pytest.raises(ValueError, match="unknown dataset kind"):
        DatasetSpec(kind="nope")


def test_nfe_to_steps_matches_sampler_cost() -> None:
    """EN: NFE is the budget; RK4 needs four evaluations per step.
    CN: NFE 是预算；RK4 每步需要四次评估。"""
    assert nfe_to_steps(10, "euler") == 10
    assert nfe_to_steps(10, "rk4") == 3
    with pytest.raises(ValueError, match="nfe"):
        nfe_to_steps(0, "euler")
