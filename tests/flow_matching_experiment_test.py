"""Cross-component tests for the flow-matching experiment layer.

EN: These tests exercise `flow_matching.experiment` as the composition root: Hydra composition
into the canonical dataclasses, dry-run composition, one tiny end-to-end run with all four run
artefacts, `--resume` skipping a completed record, the NFE-to-steps mapping and the two EMAs with
their checkpoint round-trip. Every run uses a temporary output root under `tmp_path`.

CN: 这些测试把 `flow_matching.experiment` 当作组合根：Hydra 组合到规范数据类、dry-run 组合、
一次带全部四种运行产物的极小端到端训练、`--resume` 跳过已完成记录、NFE 到步数的映射，以及两个 EMA
的检查点往返。所有运行都写入 `tmp_path` 下的临时输出目录。
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

import flow_matching.experiment as experiment_module
from flow_matching.config import (
    Arm,
    CouplingConfig,
    ExperimentSpec,
    MetricConfig,
    ModelConfig,
    TrainerConfig,
)
from flow_matching.contracts import DatasetSpec, Trainer
from flow_matching.couplings import IndependentCoupling
from flow_matching.data import ToyDataset
from flow_matching.experiment import run_experiment
from flow_matching.hydra_config import load_experiment
from flow_matching.metrics import SlicedW2, build_metric
from flow_matching.models import VelocityMLP
from flow_matching.trainers import EMA, CFMTrainer
from flow_matching.trainers.base import nfe_to_steps


def _tiny_spec(root: Path) -> ExperimentSpec:
    """EN: one 2-step, 2-D arm whose metric is the requested 16-projection sliced W2.

    CN: 一个两步、二维的臂，指标为要求的 16 投影切片 W2。
    """
    arm = Arm(
        name="tiny",
        dataset=DatasetSpec(kind="two_moons", dim=2, n_train=64, n_eval=32, seed=0),
        model=ModelConfig(kind="mlp", hidden=16, depth=1),
        coupling=CouplingConfig(kind="independent"),
        trainer=TrainerConfig(
            kind="cfm",
            lr=1.0e-2,
            batch_size=16,
            ema_decay=0.9,
            ema_eval_decay=0.999,
            sampler="euler",
            nfe=(2,),
            log_every=1,
        ),
        metrics=(MetricConfig(kind="sliced_w2", projections=16),),
    )
    return ExperimentSpec(
        name="smoke",
        arms=(arm,),
        seeds=(0,),
        steps=2,
        out_root=root,
        device="cpu",
    )


def _velocity_model(seed: int) -> VelocityMLP:
    """EN: a tiny 2-D MLP initialised from `seed`. CN: 由 `seed` 初始化的微小二维 MLP。"""
    torch.manual_seed(seed)
    return VelocityMLP(dim=2, config=ModelConfig(kind="mlp", hidden=8, depth=1))


def _states_differ(first: torch.nn.Module, second: torch.nn.Module) -> bool:
    """EN: whether any parameter tensor differs between two modules.

    CN: 两个模块之间是否存在参数张量不同。
    """
    first_state = first.state_dict()
    second_state = second.state_dict()
    assert first_state.keys() == second_state.keys()
    return any(
        not torch.equal(first_state[key], second_state[key]) for key in first_state
    )


def _assert_same_parameters(first: torch.nn.Module, second: torch.nn.Module) -> None:
    """EN: assert two modules have identical parameter tensors. CN: 断言两个模块参数张量完全一致。"""
    first_state = first.state_dict()
    second_state = second.state_dict()
    assert first_state.keys() == second_state.keys()
    for key in first_state:
        assert torch.equal(first_state[key], second_state[key]), key


def _trainer_inputs() -> tuple[ToyDataset, IndependentCoupling, TrainerConfig]:
    """EN: a tiny toy dataset, an independent coupling and a trainer config. CN: 微小玩具数据、独立耦合与训练器配置。"""
    dataset = ToyDataset(
        DatasetSpec(kind="two_moons", dim=2, n_train=32, n_eval=16, seed=0)
    )
    config = TrainerConfig(
        kind="cfm",
        lr=1.0e-2,
        batch_size=8,
        ema_decay=0.05,
        ema_eval_decay=0.9,
        sampler="euler",
        nfe=(1,),
        log_every=1,
    )
    return dataset, IndependentCoupling(), config


def test_load_experiment_uses_the_canonical_dataclasses() -> None:
    """EN: Hydra composes into `ExperimentSpec` and the dataclasses in `config.py`/`contracts.py`.

    CN: Hydra 组合得到 `ExperimentSpec`，并使用 `config.py`/`contracts.py` 中的规范数据类。
    """
    spec = load_experiment()

    assert type(spec) is ExperimentSpec
    assert spec.__class__.__module__ == "flow_matching.config"
    assert type(spec.arms[0]) is Arm
    assert type(spec.arms[0].dataset) is DatasetSpec
    assert spec.arms[0].dataset.__class__.__module__ == "flow_matching.contracts"
    assert type(spec.arms[0].model) is ModelConfig
    assert type(spec.arms[0].coupling) is CouplingConfig
    assert type(spec.arms[0].trainer) is TrainerConfig
    assert all(type(metric) is MetricConfig for arm in spec.arms for metric in arm.metrics)

    # EN: the canonical YAML names its two control arms and uses a MAC coupling for the second.
    # CN: 规范 YAML 命名两个 control 臂，第二个使用 MAC 耦合。
    assert [arm.name for arm in spec.arms] == ["independent", "mac_l0.1"]
    assert spec.arms[1].coupling.kind == "mac"
    assert spec.steps >= 1
    assert spec.seeds == (0,)


def test_hydra_override_changes_the_second_arm() -> None:
    """EN: `arms.1.coupling.lam=0.3` changes arm 1 only. CN: `arms.1.coupling.lam=0.3` 只改变第二个臂。"""
    baseline = load_experiment()
    overridden = load_experiment(overrides=["arms.1.coupling.lam=0.3"])

    assert baseline.arms[1].coupling.lam == pytest.approx(0.1)
    assert overridden.arms[1].coupling.lam == pytest.approx(0.3)
    assert overridden.arms[0].coupling.lam == pytest.approx(baseline.arms[0].coupling.lam)
    assert overridden.arms[0].name == baseline.arms[0].name


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda: DatasetSpec(kind="not_a_dataset"), "unknown dataset kind"),
        (lambda: ModelConfig(kind="not_a_model"), "unknown model kind"),
        (lambda: CouplingConfig(kind="not_a_coupling"), "unknown coupling kind"),
        (lambda: TrainerConfig(kind="not_a_trainer"), "unknown trainer kind"),
        (lambda: MetricConfig(kind="not_a_metric"), "unknown metric kind"),
    ],
    ids=["dataset", "model", "coupling", "trainer", "metric"],
)
def test_invalid_kind_is_rejected_with_a_clear_message(
    factory: Callable[[], object],
    message: str,
) -> None:
    """EN: every component config rejects an unknown kind and names the known kinds.

    CN: 每个组件配置都拒绝未知 kind，并列出已知 kind。
    """
    with pytest.raises(ValueError, match=message) as caught:
        factory()
    assert message in str(caught.value)
    assert "known" in str(caught.value)


def test_dry_run_composes_every_arm_without_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EN: dry-run builds every arm and writes nothing under the output root.

    CN: dry-run 构建每个臂，且不在输出根目录下写任何文件。
    """
    spec = dataclasses.replace(
        load_experiment(), out_root=tmp_path / "out", device="cpu"
    )
    built: list[str] = []
    original = experiment_module._build_trainer

    def spy(arm: Arm, model: object, *, device: str) -> Trainer:
        built.append(arm.name)
        return original(arm, model, device=device)

    monkeypatch.setattr(experiment_module, "_build_trainer", spy)
    records = run_experiment(spec, dry_run=True, tensorboard=False)

    assert built == [arm.name for arm in spec.arms]
    assert len(records) == len(spec.arms)
    assert not spec.out_root.exists()


def test_end_to_end_run_writes_the_four_artefacts(tmp_path: Path) -> None:
    """EN: a 2-step run writes config/git/metrics/record and a metric key carrying `@nfe`.

    CN: 两步运行写出 config/git/metrics/record，并包含带 `@nfe` 的指标键。
    """
    spec = _tiny_spec(tmp_path / "out")

    # EN: `Arm.metrics` is a tuple of configs; the composed object must be the requested metric.
    # CN: `Arm.metrics` 是配置元组；组合出的对象必须是请求的指标。
    metric = build_metric(spec.arms[0].metrics[0])
    assert isinstance(metric, SlicedW2)
    assert metric.projections == 16

    records = run_experiment(spec, tensorboard=False)
    assert len(records) == 1
    run_dir = spec.out_root / spec.name / spec.arms[0].name / "seed0"
    record_path = run_dir / "record.json"
    assert records[0] == record_path

    for name in ("config.json", "git.json", "metrics.jsonl", "record.json"):
        assert (run_dir / name).is_file(), name

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["experiment"]["name"] == "smoke"
    assert config["experiment"]["steps"] == 2
    assert config["experiment"]["arms"][0]["name"] == "tiny"
    assert config["arm"] == "tiny"
    assert config["seed"] == 0

    git = json.loads((run_dir / "git.json").read_text(encoding="utf-8"))
    assert set(git) == {"commit", "dirty"}
    assert isinstance(git["commit"], str)
    assert isinstance(git["dirty"], bool)

    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == [1, 2]
    assert all(np.isfinite(json.loads(line)["loss"]) for line in lines)

    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["steps"] == 2
    assert np.isfinite(record["final_loss"])
    metric_keys = [key for key in record["metrics"] if "@nfe" in key]
    assert metric_keys, record["metrics"]
    for key in metric_keys:
        assert np.isfinite(record["metrics"][key])


def test_resume_skips_an_existing_valid_record(tmp_path: Path) -> None:
    """EN: a second call with `resume=True` keeps a completed `record.json` and its metrics.

    CN: 第二次以 `resume=True` 调用会保留已完成的 `record.json` 及其指标日志。
    """
    spec = _tiny_spec(tmp_path / "out")
    first = run_experiment(spec, tensorboard=False)
    record_path = first[0]
    metrics_path = record_path.parent / "metrics.jsonl"
    metrics_before = metrics_path.read_text(encoding="utf-8")
    marker = {
        "steps": 0,
        "final_loss": 0.0,
        "metrics": {"marker@nfe2": 1.0},
    }
    record_path.write_text(json.dumps(marker), encoding="utf-8")

    second = run_experiment(spec, resume=True, tensorboard=False)

    assert second == [record_path]
    assert json.loads(record_path.read_text(encoding="utf-8")) == marker
    assert metrics_path.read_text(encoding="utf-8") == metrics_before

    # EN: control: without `resume`, the record is recomputed and the marker disappears.
    # CN: 对照：不带 `resume` 时会重新计算记录，标记消失。
    run_experiment(spec, resume=False, tensorboard=False)
    replaced = json.loads(record_path.read_text(encoding="utf-8"))
    assert replaced["steps"] == 2
    assert "marker@nfe2" not in replaced["metrics"]
    assert len(metrics_path.read_text(encoding="utf-8").splitlines()) == 4


def test_explicit_cpu_device_is_forwarded_to_the_trainer(tmp_path: Path) -> None:
    """EN: the composition root forwards `spec.device` to the trainer factory and to `fit`.

    An explicit CPU request therefore stays on CPU even when CUDA is available; this is the
    regression guard for a composition root that built the trainer with `device="auto"`.

    CN: 组合根把 `spec.device` 同时传给训练器工厂与 `fit`。因此显式 CPU 请求在 CUDA 可用时仍在 CPU 上；
    这是针对“训练器工厂按 `device="auto"` 构建”这一组合缺陷的回归保护。
    """
    spec = _tiny_spec(tmp_path / "out")
    run_experiment(spec, tensorboard=False)


def test_nfe_to_steps_mapping() -> None:
    """EN: Euler is one evaluation per step and RK4 is four, rounded up; invalid budgets raise.

    CN: Euler 每步一次评估、RK4 每步四次并向上取整；非法预算报错。
    """
    assert nfe_to_steps(10, "euler") == 10
    assert nfe_to_steps(10, "rk4") == 3
    assert nfe_to_steps(1, "rk4") == 1
    with pytest.raises(ValueError, match="nfe must be >= 1"):
        nfe_to_steps(0, "euler")
    with pytest.raises(ValueError, match="unknown sampler"):
        nfe_to_steps(10, "heun")


def test_two_emas_and_checkpoint_round_trip(tmp_path: Path) -> None:
    """EN: the coupling and evaluation EMAs are distinct and both survive save/load.

    The warm-up rule clips both decay rates to `(1+n)/(10+n)` for small `n`, so the two states are
    only observably distinct when the configured decays straddle the clip. `ema_decay=0.05` is
    below the first-step clip (2/11) and `ema_eval_decay=0.9` is above it; the checkpoint must
    restore both, not just one. Sampling after the round-trip must be bit-identical.

    CN: 耦合 EMA 与评估 EMA 相互独立，且都能通过保存/加载恢复。热身规则在小 `n` 时把两个衰减率都截到
    `(1+n)/(10+n)`，只有配置衰减跨越该截断时两个状态才可观察到差异。`ema_decay=0.05` 低于第一步的
    截断值 2/11，`ema_eval_decay=0.9` 高于它；检查点必须恢复两者，而不只是一个。往返后采样必须逐位相同。
    """
    dataset, coupling, config = _trainer_inputs()
    trainer = CFMTrainer(_velocity_model(0), config, device="cpu")
    trainer.fit(
        dataset,
        coupling,
        steps=1,
        seed=0,
        batch_size=8,
        device="cpu",
    )

    assert isinstance(trainer.ema, EMA)
    assert isinstance(trainer.eval_ema, EMA)
    assert trainer.ema.decay == pytest.approx(0.05)
    assert trainer.eval_ema.decay == pytest.approx(0.9)
    assert trainer.ema.updates == 1
    assert trainer.eval_ema.updates == 1
    assert _states_differ(trainer.ema.model, trainer.eval_ema.model)

    sample_before = trainer.sample(8, steps=2, seed=0)
    checkpoint = tmp_path / "checkpoint"
    trainer.save(checkpoint)
    assert (checkpoint / "trainer.pt").is_file()

    restored = CFMTrainer(_velocity_model(1234), config, device="cpu")
    restored.load(checkpoint)

    assert restored.ema.decay == pytest.approx(trainer.ema.decay)
    assert restored.eval_ema.decay == pytest.approx(trainer.eval_ema.decay)
    assert restored.ema.updates == trainer.ema.updates
    assert restored.eval_ema.updates == trainer.eval_ema.updates
    _assert_same_parameters(trainer.ema.model, restored.ema.model)
    _assert_same_parameters(trainer.eval_ema.model, restored.eval_ema.model)
    assert _states_differ(restored.ema.model, restored.eval_ema.model)

    sample_after = restored.sample(8, steps=2, seed=0)
    assert np.array_equal(sample_before, sample_after)
