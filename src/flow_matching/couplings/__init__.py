"""Couplings: turn two point pools into the pairs of one training step.

EN: Couplings turn two point pools into the pairs of one training step. Every coupling implements
`Coupling.pairs` and returns a `PairBatch`; pair sampling has one implementation, in `sampling.py`.
`build_coupling` constructs the arms whose dependencies are entirely described by a `CouplingConfig`;
the teacher and learned-cost arms need training artefacts (a teacher bank, a cost network) and raise
a clear error when those are missing instead of silently degrading to another arm.
CN: 耦合：把两个点池变成一步训练所需的配对。每种耦合都实现 `Coupling.pairs` 并返回 `PairBatch`；
配对采样只在 `sampling.py` 实现一次。`build_coupling` 从 `CouplingConfig` 构造无外部依赖的臂；
teacher 与 learned-cost 臂需要训练产物（teacher bank、代价网络），缺失时给出明确错误，绝不静默降级。
"""

from __future__ import annotations

from ..config import CouplingConfig
from ..contracts import Coupling
from .base import resolve_device
from .independent import FixedRandomCoupling, IndependentCoupling
from .learned import CostModel, LearnedCostCoupling, sinkhorn_plan_torch
from .mac import MACCoupling, MACTopKCoupling, mac_cost_direct, mac_cost_fast
from .ot import GlobalOTCoupling, OTPoolCoupling, emd_plan, sinkhorn_plan
from .sampling import sample_columns, sample_pairs, sample_rows
from .teacher import ReflowCoupling, TeacherBank, TeacherRoutedCoupling

__all__ = [
    "CostModel",
    "FixedRandomCoupling",
    "GlobalOTCoupling",
    "IndependentCoupling",
    "LearnedCostCoupling",
    "MACCoupling",
    "MACTopKCoupling",
    "OTPoolCoupling",
    "ReflowCoupling",
    "TeacherBank",
    "TeacherRoutedCoupling",
    "build_coupling",
    "emd_plan",
    "mac_cost_direct",
    "mac_cost_fast",
    "sample_columns",
    "sample_pairs",
    "sample_rows",
    "sinkhorn_plan",
    "sinkhorn_plan_torch",
]


def build_coupling(
    config: CouplingConfig,
    *,
    device: str = "auto",
    teacher: TeacherBank | None = None,
    cost: CostModel | None = None,
) -> Coupling:
    """EN: construct a coupling from its typed config.

    The teacher and learned-cost kinds need artefacts that a config cannot name: pass
    `teacher=TeacherBank(x0, x1)` or `cost=<callable (x0_pool, x1_pool) -> cost matrix>`. Omitting
    one raises `ValueError` with the missing dependency, rather than falling back to another arm.
    `device="auto"` resolves to CUDA when available; it is used to place the teacher bank, while the
    context device governs the pair tensors.

    CN: 从类型化配置构造耦合。teacher 与 learned-cost 需要配置无法命名的产物：传
    `teacher=TeacherBank(x0, x1)` 或 `cost=<(x0_pool, x1_pool) -> 代价矩阵>`。缺失时抛出带依赖名的
    `ValueError`，而不是退回其他臂。`device="auto"` 在可用时解析为 CUDA，用于放置 teacher bank；
    配对张量的设备由上下文决定。
    """
    target = resolve_device(device)
    kind = config.kind
    if kind == "independent":
        return IndependentCoupling()
    if kind == "fixed_random":
        return FixedRandomCoupling()
    if kind == "ot_pool":
        return OTPoolCoupling(pool=config.pool, solver=config.plan, reg=config.reg)
    if kind == "global_ot":
        return GlobalOTCoupling()
    if kind == "mac":
        return MACCoupling(reg=config.reg, plan=config.plan, warmup=config.warmup, lam=config.lam, pool=config.pool)
    if kind == "teacher_routed":
        if teacher is None:
            raise ValueError(
                "teacher_routed needs a teacher bank (noise points and teacher endpoints); "
                "pass teacher=TeacherBank(x0, x1) to build_coupling"
            )
        return TeacherRoutedCoupling(teacher.to(target))
    if kind == "reflow":
        if teacher is None:
            raise ValueError(
                "reflow needs a teacher bank (noise points and teacher endpoints); "
                "pass teacher=TeacherBank(x0, x1) to build_coupling"
            )
        return ReflowCoupling(teacher.to(target))
    if kind == "learned_cost":
        if cost is None:
            raise ValueError(
                "learned_cost needs a differentiable cost model; "
                "pass cost=<callable (x0_pool, x1_pool) -> cost matrix> to build_coupling"
            )
        return LearnedCostCoupling(cost, reg=config.reg, pool=config.pool)
    raise ValueError(f"unknown coupling kind {kind!r}")
