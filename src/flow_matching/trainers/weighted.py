"""Weighted CFM trainer for `mac_topk`-style per-pair objectives.

EN: `WeightedCFMTrainer` is the CFM loop with a per-pair weighting: the loss is
`sum_i w_i loss_i / sum_i w_i`, optionally mixed with the plain unweighted CFM term by
`TrainerConfig.weight_lambda`. The coupling owns the weights; this trainer validates them. A zero
weight excludes that pair, which is the natural `mac_topk` mask.

CN: `WeightedCFMTrainer` 是带逐配对权重的 CFM 循环：损失为 `sum_i w_i loss_i / sum_i w_i`，
并可由 `TrainerConfig.weight_lambda` 与普通未加权 CFM 项混合。权重由耦合提供，训练器负责校验。
零权重表示排除该配对，这正是 `mac_topk` 的自然掩码。
"""

from __future__ import annotations

import torch
from jaxtyping import Float
from torch import nn

from ..config import TrainerConfig
from .base import cfm_loss
from .cfm import CFMTrainer


class WeightedCFMTrainer(CFMTrainer):
    """CFM trainer that applies `PairBatch.weights` to the per-pair loss.

    EN: `TrainerConfig.weight_lambda` is the share of the *plain* CFM term:
    `loss = (1 - lambda) * weighted + lambda * plain`. The default `0.0` is therefore the pure
    weighted objective, and `1.0` recovers the unweighted trainer. When `require_weights` is true
    (the default) a step whose coupling returns no weights raises instead of silently falling
    back to CFM.

    CN: `TrainerConfig.weight_lambda` 是**普通** CFM 项的占比：
    `loss = (1 - lambda) * weighted + lambda * plain`。因此默认 `0.0` 是纯加权目标，
    `1.0` 退化为未加权训练器。`require_weights` 为真（默认）时，耦合未提供权重的步会报错，
    而不是静默回退到 CFM。
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainerConfig,
        *,
        device: str = "auto",
        require_weights: bool = True,
    ) -> None:
        super().__init__(model, config, device=device)
        mix = float(config.weight_lambda)
        if not 0.0 <= mix <= 1.0:
            raise ValueError(f"weight_lambda must be in [0, 1], got {mix}")
        self.weight_lambda = mix
        self.require_weights = bool(require_weights)

    def _compute_loss(
        self,
        prediction: Float[torch.Tensor, "b d"],
        target: Float[torch.Tensor, "b d"],
        weights: Float[torch.Tensor, " b"] | None,
    ) -> Float[torch.Tensor, ""]:
        """Weighted CFM, mixed with the plain term by `weight_lambda`."""
        if weights is None:
            if self.require_weights:
                raise ValueError(
                    "WeightedCFMTrainer requires PairBatch.weights; this coupling returned none"
                )
            return cfm_loss(prediction, target)
        weighted = cfm_loss(prediction, target, weights=weights)
        if self.weight_lambda == 0.0:
            return weighted
        plain = cfm_loss(prediction, target)
        return (1.0 - self.weight_lambda) * weighted + self.weight_lambda * plain
