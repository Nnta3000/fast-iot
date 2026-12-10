"""Independent and fixed-random couplings.

EN: Independent and fixed-random couplings. The first draws fresh noise and a fresh data partner
every step; the second freezes the noise pool, the target pool and one permutation. Both are
control arms that use no transport plan.
CN: 独立耦合与固定随机耦合。前者每步现抽噪声与数据伙伴，后者冻结噪声池、目标池与一个固定置换；
两者都是不依赖计划的 control 臂。
"""

from __future__ import annotations

import numpy as np
import torch
from jaxtyping import Float, Int

from ..contracts import CouplingContext, PairBatch
from .base import check_pools, gather_pairs, require_batch_size, take_rows
from .sampling import sample_rows


class IndependentCoupling:
    """EN: fresh Gaussian noise and an i.i.d. data partner on every step.

    The noise is drawn from `context.rng` at the pool dimension, not read from `x0_pool`; the data
    partner is drawn **with replacement** from `x1_pool`. This is the reference arm: no plan, no
    model, no state.

    CN: 每一步现抽高斯噪声与独立同分布的数据伙伴。噪声由 `context.rng` 在池维度上生成，不读取 `x0_pool`；
    数据伙伴从 `x1_pool` **有放回**抽取。这是参考臂：无计划、无模型、无状态。
    """

    name: str

    def __init__(self) -> None:
        self.name = "independent"

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: draw `batch_size` independent pairs. CN: 抽取 `batch_size` 个独立配对。"""
        _, target_size, dimension = check_pools(context)
        require_batch_size(batch_size, available=target_size, what="target pool")
        noise = context.rng.standard_normal((batch_size, dimension))
        x0 = torch.as_tensor(noise, dtype=context.x1_pool.dtype, device=context.device)
        rows = sample_rows(target_size, batch_size, context.rng, replace=True)
        x1 = take_rows(context.x1_pool, rows).detach().to(context.device)
        return PairBatch(x0=x0, x1=x1)


class FixedRandomCoupling:
    """EN: one frozen noise pool, one frozen target pool and one fixed permutation between them.

    The first call caches both pools and a random permutation of the target pool; every later call
    samples rows and reads the partner through that permutation. It is the control for
    `GlobalOTCoupling`: same fixed pools, no optimality. The two pools must have the same number of
    points, otherwise the permutation cannot be applied to an arbitrary row sample. As with global
    OT, later context pools are ignored by design.

    CN: 一个冻结的噪声池、一个冻结的目标池，以及两者之间的一个固定置换。首次调用缓存两个池和目标池的随机
    置换；之后每次抽样行并通过该置换读取伙伴。它是 `GlobalOTCoupling` 的 control：池相同，但没有最优性。
    两个池的点数必须相同，否则置换无法作用于任意行样本。与 global OT 一样，后续上下文池按设计被忽略。
    """

    name: str

    def __init__(self) -> None:
        self.name = "fixed_random"
        self._x0_pool: Float[torch.Tensor, "n d"] | None = None
        self._x1_pool: Float[torch.Tensor, "n d"] | None = None
        self._permutation: Int[np.ndarray, "n"] | None = None

    def _initialise(
        self,
        x0_pool: Float[torch.Tensor, "n d"],
        x1_pool: Float[torch.Tensor, "n d"],
        rng: np.random.Generator,
    ) -> None:
        """EN: freeze the pools and draw the fixed permutation once. CN: 冻结池并只抽一次固定置换。"""
        if x0_pool.shape[0] != x1_pool.shape[0]:
            raise ValueError(
                "fixed_random needs equal pool sizes, got "
                f"{x0_pool.shape[0]} source and {x1_pool.shape[0]} target points"
            )
        self._x0_pool = x0_pool.detach()
        self._x1_pool = x1_pool.detach()
        # EN: a full permutation is `sample_rows(n, n, rng)`; no separate index logic.
        # CN: 完整置换就是 `sample_rows(n, n, rng)`；不另写取下标逻辑。
        self._permutation = sample_rows(int(x0_pool.shape[0]), int(x0_pool.shape[0]), rng)

    def pairs(self, context: CouplingContext, *, batch_size: int) -> PairBatch:
        """EN: sample rows and pair each with its fixed-permutation partner. CN: 抽样行并按固定置换配对。"""
        check_pools(context)
        if self._permutation is None:
            self._initialise(context.x0_pool, context.x1_pool, context.rng)
        if self._x0_pool is None or self._x1_pool is None or self._permutation is None:
            raise RuntimeError("fixed-random pool cache is inconsistent")  # pragma: no cover - defensive
        if (
            self._x0_pool.shape != context.x0_pool.shape
            or self._x1_pool.shape != context.x1_pool.shape
        ):
            raise ValueError(
                "fixed_random freezes its pools at the first call; the context pool shape changed "
                f"from {(tuple(self._x0_pool.shape), tuple(self._x1_pool.shape))} to "
                f"{(tuple(context.x0_pool.shape), tuple(context.x1_pool.shape))}"
            )
        size = int(self._x0_pool.shape[0])
        require_batch_size(batch_size, available=size, what="fixed pool")
        rows = sample_rows(size, batch_size, context.rng)
        columns = self._permutation[rows]
        return gather_pairs(
            x0_pool=self._x0_pool,
            x1_pool=self._x1_pool,
            rows=rows,
            columns=columns,
            device=context.device,
            detach=True,
        )
