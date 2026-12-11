"""Typed configuration for flow-matching experiments.

CN: 所有组件配置都在这里；各子包只实现行为，不重复定义配置。臂（arm）是数据，不是类。
EN: All component configs live here; subpackages implement behaviour and do not duplicate configs.
An arm is data, not a class.

The canonical dataclasses are also the Hydra schema. `hydra.py` only registers and composes
them; there is no second set of Hydra-only classes. `__post_init__` normalises the list values
that OmegaConf produces back to immutable tuples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from .contracts import DatasetSpec, SAMPLERS, SamplerName

MODEL_KINDS = frozenset({"mlp", "dit"})
COUPLING_KINDS = frozenset(
    {
        "independent",
        "fixed_random",
        "ot_pool",
        "global_ot",
        "mac",
        "mac_topk",
        "teacher_routed",
        "reflow",
        "learned_cost",
    }
)
TRAINER_KINDS = frozenset({"flow_matching", "cfm", "weighted_cfm", "learned_cost", "drift"})
DRIFT_FIELD_KINDS = frozenset({"paper", "score_x", "score_z"})
METRIC_KINDS = frozenset({"sliced_w2", "energy", "exact_w2", "straightness", "fid"})
PLAN_SOLVERS = frozenset({"emd", "sinkhorn"})
ACTIVATIONS = frozenset({"silu", "relu", "gelu"})

ModelKind = str
CouplingKind = str
TrainerKind = str
DriftFieldKind = str
MetricKind = str
PlanSolver = str


@dataclass(frozen=True)
class ModelConfig:
    kind: ModelKind = "mlp"
    hidden: int = 128
    depth: int = 2
    activation: str = "silu"
    time_features: int = 4
    # DiT only
    patch: int = 4
    image_size: int = 32
    base_channels: int = 256
    blocks: int = 6

    def __post_init__(self) -> None:
        if self.kind not in MODEL_KINDS:
            raise ValueError(f"unknown model kind {self.kind!r}; known: {sorted(MODEL_KINDS)}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {self.activation!r}; known: {sorted(ACTIVATIONS)}")
        if self.hidden < 1 or self.depth < 1:
            raise ValueError("hidden and depth must be positive")
        if self.patch < 1 or self.image_size < 1:
            raise ValueError("patch and image_size must be positive")


@dataclass(frozen=True)
class CouplingConfig:
    kind: CouplingKind = "independent"
    reg: float = 0.5
    plan: PlanSolver = "sinkhorn"
    pool: int = 256
    warmup: int = 0
    lam: float = 0.0
    top_fraction: float = 0.3
    teacher_steps: int = 20
    teacher_bank_factor: int = 10

    def __post_init__(self) -> None:
        if self.kind not in COUPLING_KINDS:
            raise ValueError(f"unknown coupling kind {self.kind!r}; known: {sorted(COUPLING_KINDS)}")
        if self.plan not in PLAN_SOLVERS:
            raise ValueError(f"unknown plan solver {self.plan!r}; known: {sorted(PLAN_SOLVERS)}")
        if self.pool < 2:
            raise ValueError("pool must be >= 2")
        if self.reg <= 0:
            raise ValueError("reg must be > 0")
        if self.warmup < 0 or self.teacher_steps < 1 or self.teacher_bank_factor < 1:
            raise ValueError("warmup, teacher_steps and teacher_bank_factor are invalid")
        if not 0 < self.top_fraction <= 1:
            raise ValueError("top_fraction must be in (0, 1]")


@dataclass(frozen=True)
class TrainerConfig:
    """Shared trainer fields. Instantiate a child for an actual trainer."""

    kind: TrainerKind = "cfm"
    lr: float = 1.0e-3
    batch_size: int = 256
    ema_decay: float = 0.999
    log_every: int = 10

    def __post_init__(self) -> None:
        if self.kind not in TRAINER_KINDS:
            raise ValueError(f"unknown trainer kind {self.kind!r}; known: {sorted(TRAINER_KINDS)}")
        if self.lr <= 0:
            raise ValueError("lr must be > 0")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 0 < self.ema_decay <= 1:
            raise ValueError("EMA decay must be in (0, 1]")
        if self.log_every < 1:
            raise ValueError("log_every must be >= 1")


@dataclass(frozen=True)
class FlowMatchingTrainerConfig(TrainerConfig):
    """Shared flow-matching fields: final EMA, ODE sampler and NFE grid."""

    kind: TrainerKind = "flow_matching"
    ema_eval_decay: float = 0.9999
    sampler: SamplerName = "euler"
    nfe: tuple[int, ...] = (1, 10, 50)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.nfe, tuple):
            raise TypeError("nfe must be a tuple; the config loader normalises YAML lists")
        if self.sampler not in SAMPLERS:
            raise ValueError(f"unknown sampler {self.sampler!r}; known: {sorted(SAMPLERS)}")
        if not 0 < self.ema_eval_decay <= 1:
            raise ValueError("EMA eval decay must be in (0, 1]")
        if not self.nfe or any(value < 1 for value in self.nfe):
            raise ValueError("nfe must be a non-empty tuple of positive values")


@dataclass(frozen=True)
class CFMTrainerConfig(FlowMatchingTrainerConfig):
    """Conditional flow matching (the concrete CFM trainer)."""

    kind: TrainerKind = "cfm"


@dataclass(frozen=True)
class WeightedCFMTrainerConfig(CFMTrainerConfig):
    """CFM with per-pair weights (MAC top-k)."""

    kind: TrainerKind = "weighted_cfm"
    weight_lambda: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0.0 <= self.weight_lambda <= 1.0:
            raise ValueError(f"weight_lambda must be in [0, 1], got {self.weight_lambda}")


@dataclass(frozen=True)
class LearnedCostTrainerConfig(CFMTrainerConfig):
    """CFM plus a learned cost network and a differentiable plan."""

    kind: TrainerKind = "learned_cost"
    cost_lr: float = 1.0e-3
    sinkhorn_reg: float = 0.1
    sinkhorn_iters: int = 40
    cost_weight: float = 1.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cost_lr <= 0:
            raise ValueError("cost_lr must be > 0")
        if self.sinkhorn_reg <= 0:
            raise ValueError(f"sinkhorn_reg must be > 0, got {self.sinkhorn_reg}")
        if self.sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1, got {self.sinkhorn_iters}")
        if self.cost_weight <= 0:
            raise ValueError(f"cost_weight must be > 0, got {self.cost_weight}")


@dataclass(frozen=True)
class DriftTrainerConfig(TrainerConfig):
    """One-step drifting trainer: kernel temperatures, positives and field kind.

    EN: The generated batch is the negative set; `n_pos` real samples are drawn each step.
    `field_kind="paper"` is the current Algorithm 2 field. `"score_x"` and `"score_z"` are the
    isolated Gaussian score-field comparison; they require one temperature and use separate
    softmaxes with same-batch negatives and diagonal removal. Feature extraction is identity in
    the first package slice; a pretrained encoder can be injected later without changing this
    config's trainer contract.
    CN: 生成批次是负样本；每步抽取 `n_pos` 个真实正样本。`field_kind="paper"` 是当前 Algorithm 2 场；
    `"score_x"` 与 `"score_z"` 是隔离的高斯分数场比较，要求一个温度，并使用分离 softmax、同批负样本
    与对角线去除。首个包内版本使用恒等特征；预训练编码器后续注入，不改变训练器契约。
    """

    kind: TrainerKind = "drift"
    temperatures: tuple[float, ...] = (0.05,)
    n_pos: int = 64
    feature_kind: str = "identity"
    field_kind: DriftFieldKind = "paper"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.temperatures, tuple):
            raise TypeError("temperatures must be a tuple; the config loader normalises YAML lists")
        if not self.temperatures or any(value <= 0 for value in self.temperatures):
            raise ValueError("temperatures must be a non-empty tuple of positive floats")
        if self.n_pos < 1:
            raise ValueError("n_pos must be >= 1")
        if self.feature_kind != "identity":
            raise ValueError(f"unknown feature_kind {self.feature_kind!r}; known: ['identity']")
        if self.field_kind not in DRIFT_FIELD_KINDS:
            raise ValueError(
                f"unknown field_kind {self.field_kind!r}; known: {sorted(DRIFT_FIELD_KINDS)}"
            )
        if self.field_kind != "paper" and len(self.temperatures) != 1:
            raise ValueError(
                "the score_x and score_z fields use one Gaussian bandwidth/noise scale; "
                f"got temperatures={self.temperatures}"
            )


@dataclass(frozen=True)
class MetricConfig:
    kind: MetricKind = "sliced_w2"
    projections: int = 512
    seed: int = 0
    reference_size: int = 4096
    exact_size: int = 1024

    def __post_init__(self) -> None:
        if self.kind not in METRIC_KINDS:
            raise ValueError(f"unknown metric kind {self.kind!r}; known: {sorted(METRIC_KINDS)}")
        if self.projections < 1 or self.reference_size < 1 or self.exact_size < 1:
            raise ValueError("metric sizes must be positive")


@dataclass(frozen=True)
class Arm:
    """One scientific cell: a named composition of components and overrides."""

    name: str
    dataset: DatasetSpec
    model: ModelConfig = field(default_factory=ModelConfig)
    coupling: CouplingConfig | None = field(default_factory=CouplingConfig)
    trainer: TrainerConfig = field(default_factory=CFMTrainerConfig)
    metrics: tuple[MetricConfig, ...] = (MetricConfig(),)
    overrides: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, tuple):
            raise TypeError("metrics must be a tuple; the config loader normalises YAML lists")
        if not self.name or "/" in self.name or " " in self.name:
            raise ValueError(f"arm name must be a simple slug, got {self.name!r}")
        if not self.metrics:
            raise ValueError("an arm needs at least one metric")


@dataclass(frozen=True)
class ExperimentSpec:
    """The whole experiment: arms × seeds, with the budget and output root."""

    name: str
    arms: tuple[Arm, ...]
    seeds: tuple[int, ...] = (0,)
    steps: int = 10_000
    out_root: Path = Path("experiments/out/flow_matching")
    device: str = "auto"
    resume: bool = False
    dry_run: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.arms, tuple):
            raise TypeError("arms must be a tuple; the config loader normalises YAML lists")
        if not isinstance(self.seeds, tuple) or not all(isinstance(seed, int) for seed in self.seeds):
            raise TypeError("seeds must be a tuple of ints; the config loader normalises YAML lists")
        if not isinstance(self.out_root, Path):
            raise TypeError("out_root must be a Path; the config loader normalises YAML strings")
        if not isinstance(self.steps, int):
            raise TypeError("steps must be an int; the config loader normalises YAML values")
        if not self.name or "/" in self.name:
            raise ValueError("experiment name must be a simple slug")
        if not self.arms:
            raise ValueError("an experiment needs at least one arm")
        if not self.seeds:
            raise ValueError("an experiment needs at least one seed")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            raise ValueError(f"arm names must be unique, got {names}")
