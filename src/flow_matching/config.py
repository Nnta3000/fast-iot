"""Typed configuration for generative-modelling experiments.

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
from typing import Literal

from .contracts import DatasetSpec, MeanFlowPrediction, SAMPLERS, SamplerName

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
TRAINER_KINDS = frozenset(
    {"flow_matching", "cfm", "weighted_cfm", "learned_cost", "drift", "mean_flow"}
)
METRIC_KINDS = frozenset({"sliced_w2", "energy", "exact_w2", "straightness", "fid"})
PLAN_SOLVERS = frozenset({"emd", "sinkhorn"})
ACTIVATIONS = frozenset({"silu", "relu", "gelu"})

ModelKind = str
CouplingKind = str
TrainerKind = str
DriftNormalization = Literal["joint", "separate"]
DriftPairMode = Literal["corner", "IntermediateDrift", "IntermediateMultiDrift"]
DriftLossWeighting = Literal["raw", "normalized"]
TimeSamplerKind = Literal["uniform", "logit_normal"]
TimePairing = Literal["sorted_independent", "conditional_uniform"]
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
class TimeSamplerConfig:
    """Distribution and pairing rule for the two MeanFlow times `(r, t)`.

    EN: The paper samples `r` and `t` independently from a marginal, sorts them so `t > r`,
    and sets a fraction of samples to `r = t`. `off_diagonal_prob` is the fraction with
    `r < t`; the paper's best reported setting is logit-normal(-0.4, 1.0) with 0.25.
    `pairing="conditional_uniform"` is the legacy repo sampler `r = t * U` and is kept only
    for reproducing old runs. `corner_prob` optionally adds exact `(0, 1)` mass.
    CN: 论文独立采样 `r` 与 `t`，排序使 `t > r`，并把一部分样本设为 `r=t`。
    `off_diagonal_prob` 是 `r<t` 的比例；论文最佳报告为 logit-normal(-0.4, 1.0) 配 0.25。
    `pairing="conditional_uniform"` 是旧仓库的 `r=t*U` 采样，仅用于复现旧运行。
    `corner_prob` 可选地加入精确 `(0,1)` 质量。
    """

    kind: TimeSamplerKind = "logit_normal"
    logit_mean: float = -0.4
    logit_std: float = 1.0
    pairing: TimePairing = "sorted_independent"
    off_diagonal_prob: float = 0.25
    min_time: float = 1.0e-3
    corner_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("uniform", "logit_normal"):
            raise ValueError(
                f"kind must be 'uniform' or 'logit_normal', got {self.kind!r}"
            )
        if self.pairing not in ("sorted_independent", "conditional_uniform"):
            raise ValueError(
                "pairing must be 'sorted_independent' or 'conditional_uniform', got "
                f"{self.pairing!r}"
            )
        if self.logit_std <= 0.0:
            raise ValueError(f"logit_std must be > 0, got {self.logit_std}")
        if not 0.0 <= self.off_diagonal_prob <= 1.0:
            raise ValueError(
                f"off_diagonal_prob must be in [0, 1], got {self.off_diagonal_prob}"
            )
        if not 0.0 <= self.min_time < 1.0:
            raise ValueError(f"min_time must be in [0, 1), got {self.min_time}")
        if not 0.0 <= self.corner_prob <= 1.0:
            raise ValueError(f"corner_prob must be in [0, 1], got {self.corner_prob}")


@dataclass(frozen=True)
class MeanFlowTrainerConfig(TrainerConfig):
    """One-step MeanFlow trainer: prediction space and the `(r, t)` sampler.

    EN: `prediction="x"` trains the pMF denoised-image parameterization; `"u"` trains the iMF
    average-velocity baseline. `sampler` owns the two-time distribution: the paper samples
    `r` and `t` independently, sorts them, and sets a fraction to `r=t`; the legacy
    conditional-uniform pairing is available explicitly. `grad_clip > 0` clips gradients
    before the optimiser step. `drift` optionally adds a separate grouped two-time kernel
    drift batch; see `MeanFlowDriftConfig`. `pmf_weight=0` trains only the drift term and
    requires a drift config. The default Adam learning rate is `1e-4`: the JVP
    compound field is more sensitive than plain CFM. The corresponding `Arm.coupling` must be
    `None`; MeanFlow uses independent data/noise pairs.
    CN: `prediction="x"` 训练 pMF 的去噪图像参数化；`"u"` 训练 iMF 平均速度基线。`sampler` 负责
    两时间分布：论文独立采样 `r` 与 `t`，排序，并把一部分设为 `r=t`；旧的“条件均匀”配对可显式
    选择。`grad_clip > 0` 在优化器更新前裁剪梯度。`drift` 可选地加入独立的分组两时间核漂移批次；
    见 `MeanFlowDriftConfig`。`pmf_weight=0` 只训练漂移项，且需要漂移配置。默认 Adam 学习率为
    `1e-4`：JVP 复合场比普通 CFM 更敏感。对应的 `Arm.coupling` 必须为 `None`；MeanFlow 使用独立
    的数据/噪声配对。
    """

    kind: TrainerKind = "mean_flow"
    prediction: MeanFlowPrediction = "x"
    lr: float = 1.0e-4
    sampler: TimeSamplerConfig = field(default_factory=TimeSamplerConfig)
    pmf_weight: float = 1.0
    grad_clip: float = 0.0
    drift: MeanFlowDriftConfig | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.prediction not in ("x", "u"):
            raise ValueError(f"prediction must be 'x' or 'u', got {self.prediction!r}")
        if not isinstance(self.sampler, TimeSamplerConfig):
            raise TypeError(
                f"sampler must be a TimeSamplerConfig, got {type(self.sampler).__name__}"
            )
        if self.prediction == "x" and self.sampler.min_time <= 0.0:
            raise ValueError(
                "x-prediction needs sampler.min_time > 0 for the 1/t conversion"
            )
        if self.pmf_weight < 0.0:
            raise ValueError(f"pmf_weight must be >= 0, got {self.pmf_weight}")
        if self.drift is not None and not isinstance(self.drift, MeanFlowDriftConfig):
            raise TypeError(
                f"drift must be a MeanFlowDriftConfig or None, got "
                f"{type(self.drift).__name__}"
            )
        if self.pmf_weight == 0.0 and self.drift is None:
            raise ValueError("pmf_weight=0 requires a drift config")
        if (
            self.pmf_weight == 0.0
            and self.drift is not None
            and self.drift.weight == 0.0
        ):
            raise ValueError("pmf_weight=0 requires a positive drift weight")
        if (
            self.pmf_weight == 0.0
            and self.drift is not None
            and self.drift.warmup_steps > 0
        ):
            raise ValueError("pmf_weight=0 does not use a drift warmup")
        if self.grad_clip < 0.0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")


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
class FieldConfig:
    """Base config for a drift field.

    EN: A field is a frozen object with its own estimator parameters. The subclasses below carry
    the kernel and normalization choices; `DriftTrainerConfig` holds one of them and the trainer
    builds or receives the corresponding `DriftField`.
    CN: 漂移场是带自身估计参数的冻结对象。下面的子类保存核与归一化选择；`DriftTrainerConfig`
    持有其中一个配置，训练器据此构建或接收对应的 `DriftField`。
    """

    kind: str = "field"


@dataclass(frozen=True)
class LaplacianDriftConfig(FieldConfig):
    """Laplacian kernel drift: `joint` is Algorithm 2, `separate` is the mean-shift formula.

    EN: `temperatures` may contain several scales; they are summed by a `SumDriftField`. The
    `joint` normalization is the paper's joint softmax over positives and negatives with
    row/column normalization; `separate` uses one softmax per side and the population mean-shift
    form.
    CN: `temperatures` 可包含多个尺度，由 `SumDriftField` 求和。`joint` 是论文 Algorithm 2 的
    正负联合 softmax 与行/列归一化；`separate` 是每侧独立 softmax 的均值漂移公式。
    """

    kind: str = "laplacian"
    temperatures: tuple[float, ...] = (0.05,)
    normalization: DriftNormalization = "joint"

    def __post_init__(self) -> None:
        if self.kind != "laplacian":
            raise ValueError(f"kind must be 'laplacian', got {self.kind!r}")
        if not isinstance(self.temperatures, tuple):
            raise TypeError("temperatures must be a tuple; the config loader normalises YAML lists")
        if not self.temperatures or any(value <= 0 for value in self.temperatures):
            raise ValueError("temperatures must be a non-empty tuple of positive floats")
        if self.normalization not in ("joint", "separate"):
            raise ValueError(
                f"normalization must be 'joint' or 'separate', got {self.normalization!r}"
            )


@dataclass(frozen=True)
class GaussianDriftConfig(FieldConfig):
    """Gaussian score field; `noised` evaluates the score at `z = x + sigma * epsilon`.

    EN: Both variants use the Gaussian kernel, separate positive/negative softmaxes, same-batch
    negatives and diagonal removal. `noised=False` is the clean mean-shift / score difference at
    `x`; `noised=True` is the score at the noised point, i.e. the KL-smoothed field. The field
    returns `sigma^2` times the score difference.
    CN: 两个变体都使用高斯核、分离的正负 softmax、同批负样本与对角线去除。`noised=False` 是 `x`
    处的干净均值漂移/分数差；`noised=True` 是在加噪点处的分数，即 KL 平滑场。场返回 `sigma^2`
    乘分数差。
    """

    kind: str = "gaussian"
    sigma: float = 0.05
    noised: bool = False

    def __post_init__(self) -> None:
        if self.kind != "gaussian":
            raise ValueError(f"kind must be 'gaussian', got {self.kind!r}")
        if isinstance(self.sigma, bool) or not isinstance(self.sigma, (int, float)):
            raise TypeError(f"sigma must be a number, got {self.sigma!r}")
        if float(self.sigma) <= 0.0:
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        if not isinstance(self.noised, bool):
            raise TypeError(f"noised must be a bool, got {self.noised!r}")


@dataclass(frozen=True)
class MeanFlowDriftConfig:
    """Two-time drifting term added to the MeanFlow objective.

    EN: The drift batch is split into groups with one `(r, t)` per group. Positives are
    independent data/noise draws noised to `r`; negatives are `F_theta(z_t, r, t)`. Features are
    scaled by the median pairwise distance of the positives, so the kernel bandwidth follows
    `p_r` rather than the batch's own drift norm; `feature_scale` optionally fixes that scale
    instead. `pair_mode` is `IntermediateMultiDrift` for the full two-time region,
    `IntermediateDrift` for clean-target drift at every `t`, and `corner` for the `(0, 1)`
    control. `sampler` supplies the continuous `(r,t)` pairs; its default removes the pMF
    diagonal because `r=t` has zero drift and adds a small `(0,1)` mass for the one-step task.
    `loss_weighting="raw"` computes each group's regression loss in raw feature units and
    averages uniformly over valid groups (equal pair weights; at `corner` this equals
    `DriftTrainer`'s pixel MSE). `loss_weighting="normalized"` computes the loss in the
    median-normalized feature units, which explicitly weights raw errors by `1 / s(r)^2`; it
    is kept as a named reference option rather than the default.
    CN: 在 MeanFlow 目标上加入两时间漂移项。漂移批次按组划分，每组一个 `(r,t)`。正样本是独立的
    数据/噪声配对并按 `r` 加噪；负样本是 `F_theta(z_t,r,t)`。特征按正样本的中位两两距离缩放，
    因此核带宽跟随 `p_r`，而不是批次自身的漂移范数；`feature_scale` 可选地固定该尺度。
    `pair_mode` 为 `IntermediateMultiDrift` 时覆盖完整区域，`IntermediateDrift` 时在每个 `t`
    使用干净目标，`corner` 是 `(0,1)` 对照。`sampler` 提供连续 `(r,t)` 配对；默认去掉 pMF
    对角线（`r=t` 没有漂移信号），并加入少量 `(0,1)` 质量训练一步任务。
    `loss_weighting="raw"` 在原始特征单位中计算每组回归损失并对有效组等权平均（每个配对权重相同；
    `corner` 时等于 `DriftTrainer` 的像素 MSE）。`loss_weighting="normalized"` 在中位归一化特征
    单位中计算损失，等价于显式按 `1 / s(r)^2` 加权原始误差；作为具名参考选项保留而非默认。
    """

    weight: float = 0.1
    pair_mode: DriftPairMode = "IntermediateMultiDrift"
    batch_size: int = 256
    group_size: int = 128
    positives: int = 128
    field_config: FieldConfig = field(
        default_factory=lambda: LaplacianDriftConfig(temperatures=(0.1,))
    )
    sampler: TimeSamplerConfig = field(
        default_factory=lambda: TimeSamplerConfig(
            off_diagonal_prob=1.0,
            corner_prob=0.1,
        )
    )
    min_gap: float = 0.05
    r_zero_prob: float = 0.1
    warmup_steps: int = 0
    feature_kind: str = "identity"
    r_thr: float = 1.0
    loss_weighting: DriftLossWeighting = "raw"
    feature_scale: float | None = None

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError(f"weight must be >= 0, got {self.weight}")
        if self.pair_mode not in ("corner", "IntermediateDrift", "IntermediateMultiDrift"):
            raise ValueError(
                "pair_mode must be 'corner', 'IntermediateDrift' or "
                f"'IntermediateMultiDrift', got {self.pair_mode!r}"
            )
        if self.batch_size < 2:
            raise ValueError(f"batch_size must be >= 2, got {self.batch_size}")
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2, got {self.group_size}")
        if self.batch_size % self.group_size != 0:
            raise ValueError(
                "batch_size must be divisible by group_size, got "
                f"{self.batch_size} and {self.group_size}"
            )
        if self.positives < 2:
            raise ValueError(f"positives must be >= 2, got {self.positives}")
        if not isinstance(self.field_config, FieldConfig):
            raise TypeError(
                "field_config must be a FieldConfig, got "
                f"{type(self.field_config).__name__}"
            )
        if not isinstance(self.sampler, TimeSamplerConfig):
            raise TypeError(
                f"sampler must be a TimeSamplerConfig, got {type(self.sampler).__name__}"
            )
        if not 0.0 <= self.min_gap < 1.0:
            raise ValueError(f"min_gap must be in [0, 1), got {self.min_gap}")
        if not 0.0 <= self.r_zero_prob <= 1.0:
            raise ValueError(f"r_zero_prob must be in [0, 1], got {self.r_zero_prob}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.feature_kind != "identity":
            raise ValueError(
                f"feature_kind must be 'identity' in this slice, got {self.feature_kind!r}"
            )
        if not 0.0 < self.r_thr <= 1.0:
            raise ValueError(f"r_thr must be in (0, 1], got {self.r_thr}")
        if self.loss_weighting not in ("raw", "normalized"):
            raise ValueError(
                "loss_weighting must be 'raw' or 'normalized', got "
                f"{self.loss_weighting!r}"
            )
        if self.feature_scale is not None:
            if isinstance(self.feature_scale, bool) or not isinstance(
                self.feature_scale, (int, float)
            ):
                raise TypeError(
                    f"feature_scale must be a positive number or None, got {self.feature_scale!r}"
                )
            if float(self.feature_scale) <= 0.0:
                raise ValueError(
                    f"feature_scale must be > 0, got {self.feature_scale}"
                )


@dataclass(frozen=True)
class DriftTrainerConfig(TrainerConfig):
    """One-step drifting trainer: positive samples, feature kind and a field config.

    EN: The generated batch is the negative set; `n_pos` real samples are drawn each step.
    `field_config` selects the drift field class; feature extraction is identity in the first
    package slice. A pretrained encoder can be injected later without changing this trainer
    contract.
    CN: 生成批次是负样本；每步抽取 `n_pos` 个真实正样本。`field_config` 选择漂移场类；首个包内版本
    使用恒等特征。预训练编码器后续注入，不改变训练器契约。
    """

    kind: TrainerKind = "drift"
    n_pos: int = 64
    feature_kind: str = "identity"
    field_config: FieldConfig = field(default_factory=LaplacianDriftConfig)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_pos < 1:
            raise ValueError("n_pos must be >= 1")
        if self.feature_kind != "identity":
            raise ValueError(f"unknown feature_kind {self.feature_kind!r}; known: ['identity']")
        if not isinstance(self.field_config, FieldConfig):
            raise TypeError(
                "field_config must be a FieldConfig, got "
                f"{type(self.field_config).__name__}"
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
