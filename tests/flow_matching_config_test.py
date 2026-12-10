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
    CFMTrainerConfig,
)
from flow_matching.contracts import DatasetSpec
from flow_matching.hydra_config import load_experiment
from flow_matching.trainers.base import nfe_to_steps


def _arm(name: str = "a") -> Arm:
    """EN: minimal valid arm. CN: 最小合法臂。"""
    return Arm(name=name, dataset=DatasetSpec(kind="two_moons"))


def test_experiment_spec_rejects_untyped_lists() -> None:
    """EN: normalization belongs to the loader, not to the domain dataclass.
    CN: 归一化属于加载器，不属于领域 dataclass。"""
    with pytest.raises(TypeError, match="arms must be a tuple"):
        ExperimentSpec(name="x", arms=[_arm()], seeds=(0,), out_root=Path("out"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="seeds must be a tuple"):
        ExperimentSpec(name="x", arms=(_arm(),), seeds=[0], out_root=Path("out"))  # type: ignore[arg-type]


def test_hydra_loads_the_canonical_experiment_spec() -> None:
    """EN: the adapter returns ExperimentSpec, not a Hydra-only mirror.
    CN: 适配层返回 ExperimentSpec，而不是 Hydra-only 镜像。"""
    spec = load_experiment()
    assert spec.name == "toy_mac"
    assert [arm.name for arm in spec.arms] == ["independent", "mac_l0.1"]
    assert spec.arms[0].metrics[0].kind == "sliced_w2"
    assert isinstance(spec.arms[0].trainer, CFMTrainerConfig)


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
        CFMTrainerConfig(kind="nope")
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
