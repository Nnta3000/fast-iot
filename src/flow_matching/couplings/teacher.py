"""Teacher-bank couplings: routed OT and reflow.

EN: Teacher-bank couplings: routed OT and reflow. Both take an explicit `TeacherBank` (noise points
and their teacher endpoints), because the teacher model and its bank are training artefacts that a
`CouplingConfig` cannot conjure. `build_coupling` raises a clear error when the bank is missing
instead of silently degrading to another arm.
CN: teacher bank 耦合：路由 OT 与 reflow。两者都显式接收一个 `TeacherBank`（噪声点与其 teacher 端点），
因为教师模型与 bank 是训练产物，不能由 `CouplingConfig` 凭空构造；`build_coupling` 在缺少 bank 时给出明确错误。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Float

from ..contracts import CouplingContext, PairBatch
from .base import check_pools, plan_entropy, require_batch_size, squared_euclidean, take_rows
from .ot import emd_plan
from .sampling import sample_pairs, sample_rows


@dataclass(frozen=True)
class TeacherBank:
    """EN: `n` noise points and the teacher's endpoints reached from them.

    The bank is the only teacher artefact a coupling needs; the teacher model itself is not stored
    here. Tensors may live on any device: each coupling moves the rows it samples to the context
    device, so a CPU bank works with a GPU trainer.

    CN: `n` 个噪声点以及 teacher 从它们出发到达的端点。bank 是耦合唯一需要的教师产物，教师模型本身不存
    在这里。张量可在任意设备：耦合把采到的行移到上下文设备，因此 CPU bank 可用于 GPU 训练。
    """

    x0: Float[torch.Tensor, "n d"]
    x1: Float[torch.Tensor, "n d"]

    def __post_init__(self) -> None:
        """EN: require two matching, finite, floating-point 2-D tensors. CN: 要求两个形状一致、有限、浮点的二维张量。"""
        if self.x0.ndim != 2 or self.x1.ndim != 2:
            raise ValueError(f"teacher bank tensors must be 2-D, got {tuple(self.x0.shape)} and {tuple(self.x1.shape)}")
        if self.x0.shape != self.x1.shape:
            raise ValueError(
                f"teacher bank noise and endpoints must match, got {tuple(self.x0.shape)} and {tuple(self.x1.shape)}"
            )
        if self.x0.shape[0] < 1 or self.x0.shape[1] < 1:
            raise ValueError("teacher bank must be non-empty")
        if not torch.is_floating_point(self.x0) or not torch.is_floating_point(self.x1):
            raise TypeError("teacher bank tensors must be floating point")
        if not torch.isfinite(self.x0).all() or not torch.isfinite(self.x1).all():
            raise ValueError("teacher bank contains non-finite entries")

    def __len__(self) -> int:
        """EN: number of bank points. CN: bank 点数。"""
        return int(self.x0.shape[0])

    def to(self, device: torch.device | str) -> "TeacherBank":
        """EN: a copy of the bank on `device` (dtype is preserved). CN: 位于 `device` 的 bank 副本（保持 dtype）。"""
        return TeacherBank(x0=self.x0.to(device), x1=self.x1.to(device))


class TeacherRoutedCoupling:
    """EN: route the teacher's endpoints to real data by exact OT, then train from the bank noise.

    Each step samples `batch_size` bank points and `batch_size` target points, solves the exact OT
    plan under `||T(z_i) - x1_j||²`, and returns `(z_i, x1_j)` for the matched pairs. The student
    therefore learns the noise-to-data map through where the teacher actually lands, not through a
    model-aligned cost of the student itself. The plan is stop-grad.

    CN: 用精确 OT 把 teacher 端点路由到真实数据，再从 bank 噪声训练。每步抽 `batch_size` 个 bank 点与
    `batch_size` 个目标点，在 `||T(z_i) - x1_j||²` 下解精确 OT 计划，返回匹配上的 `(z_i, x1_j)`。因此学生
    通过 teacher 实际落点学习噪声到数据的映射，而不是学生自身的模型对齐代价。计划为 stop-grad。
    """

    name: str

    def __init__(self, bank: TeacherBank) -> None:
        if not isinstance(bank, TeacherBank):
            raise TypeError("TeacherRoutedCoupling needs a TeacherBank(x0, x1), not a model or a tuple")
        self.name = "teacher_routed"
        self.bank: TeacherBank = bank

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: sample bank and data subsets, solve exact OT on the endpoints, return matched pairs.

        CN: 抽取 bank 与数据子集，在端点上解精确 OT，返回匹配好的配对。
        """
        _, target_size, dimension = check_pools(context)
        if self.bank.x0.shape[1] != dimension:
            raise ValueError(
                f"teacher bank dimension {self.bank.x0.shape[1]} does not match the context dimension {dimension}"
            )
        require_batch_size(batch_size, available=min(len(self.bank), target_size), what="teacher bank / target pool")
        bank_rows = sample_rows(len(self.bank), batch_size, context.rng)
        data_rows = sample_rows(target_size, batch_size, context.rng)
        endpoints = take_rows(self.bank.x1, bank_rows).to(
            device=context.device, dtype=context.x1_pool.dtype
        )
        data = take_rows(context.x1_pool, data_rows).to(device=context.device)
        cost = squared_euclidean(endpoints, data).cpu().numpy()
        plan = emd_plan(cost)
        rows, columns = sample_pairs(plan, context.rng, batch_size)
        noise = take_rows(self.bank.x0, bank_rows[rows]).to(
            device=context.device, dtype=context.x1_pool.dtype
        )
        target = take_rows(context.x1_pool, data_rows[columns]).to(device=context.device)
        return PairBatch(
            x0=noise.detach(),
            x1=target.detach(),
            info={"plan_entropy": plan_entropy(plan), "plan_cost": float((plan * cost).sum())},
        )


class ReflowCoupling:
    """EN: sample `(z, T(z))` teacher pairs directly, with no transport plan.

    This is the reflow reference: the student regresses the teacher's endpoint from the same noise,
    so the coupling is the identity pairing inside the bank. Unlike `TeacherRoutedCoupling`, no OT
    step is performed and the target is the teacher endpoint, not a real data point.

    CN: 直接从 bank 抽 `(z, T(z))` 教师配对，不做传输计划。这是 reflow 参照：学生对同一噪声回归 teacher
    端点，故耦合是 bank 内的恒等配对。与 `TeacherRoutedCoupling` 不同，这里不跑 OT，目标是 teacher 端点而
    非真实数据点。
    """

    name: str

    def __init__(self, bank: TeacherBank) -> None:
        if not isinstance(bank, TeacherBank):
            raise TypeError("ReflowCoupling needs a TeacherBank(x0, x1), not a model or a tuple")
        self.name = "reflow"
        self.bank: TeacherBank = bank

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: return `batch_size` identity teacher pairs from the bank. CN: 从 bank 返回 `batch_size` 个恒等教师配对。"""
        _, _, dimension = check_pools(context)
        if self.bank.x0.shape[1] != dimension:
            raise ValueError(
                f"teacher bank dimension {self.bank.x0.shape[1]} does not match the context dimension {dimension}"
            )
        require_batch_size(batch_size, available=len(self.bank), what="teacher bank")
        rows = sample_rows(len(self.bank), batch_size, context.rng)
        noise = take_rows(self.bank.x0, rows).to(device=context.device, dtype=context.x1_pool.dtype)
        endpoints = take_rows(self.bank.x1, rows).to(device=context.device, dtype=context.x1_pool.dtype)
        return PairBatch(x0=noise.detach(), x1=endpoints.detach())
