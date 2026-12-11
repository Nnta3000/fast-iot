"""Flow-matching trainers: CFM, weighted CFM and learned-cost CFM.

EN: These trainers consume a `Coupling`, own a velocity model and sample by integrating an
ODE. The concrete CFM class is not the general trainer; see `trainers.drift` for the one-step
alternative.
CN: 这些训练器消费 `Coupling`、拥有速度模型并通过积分 ODE 采样。具体 CFM 类不是通用训练器；
一步式替代见 `trainers.drift`。
"""

from __future__ import annotations

from .cfm import CFMTrainer
from .learned_cost import LearnedCostTrainer
from .weighted import WeightedCFMTrainer

__all__ = ["CFMTrainer", "LearnedCostTrainer", "WeightedCFMTrainer"]
