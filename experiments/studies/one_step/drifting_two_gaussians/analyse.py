"""
EN: **Figure for the one-step drifting two-Gaussian toy.**

    Builds `F15_drift_two_gaussians` from the study's records and snapshot file, and writes the
    metadata pair (CSV + caption) next to the other figures. Every plotted sample comes from the
    stored snapshots; no number is retyped from a report. The target parameters are checked
    against the brief before drawing.

CN: **一步式 drifting 双高斯 toy 的图。** 从研究的记录与快照文件构建 `F15_drift_two_gaussians`，
    并把元数据（CSV + caption）写到其它图旁边。每个被画的样本都来自已保存的快照，不从报告手抄数字。
    画图前会用任务书中的目标参数校验快照。

    python -m experiments.studies.one_step.drifting_two_gaussians.analyse --tag v1
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.figures.metadata import (  # noqa: E402
    FigureError,
    check_values,
    load_records,
    print_caption,
    write_metadata,
)
from experiments.figures.style import (  # noqa: E402
    add_footer,
    add_title,
    apply_style,
    colour,
    save,
)

OUT: Path = _REPO_ROOT / "experiments" / "out" / "one_step" / "drifting_two_gaussians"
FIGURE_NAME = "F15_drift_two_gaussians"
TARGET_PLOT_POINTS = 1200
TARGET_BASE_SIGMA = 0.1
TARGET_NOISE = 0.4
EXPECTED_TARGET: dict[str, float] = {
    "centre": 2.0,
    "sigma": math.hypot(TARGET_BASE_SIGMA, TARGET_NOISE),
}


@dataclass(frozen=True)
class _Instance:
    """The validated record fields used by the figure."""

    config: Mapping[str, object]
    dataset: Mapping[str, object]
    target: Mapping[str, object]
    model: Mapping[str, object]
    trainer: Mapping[str, object]


def _mapping(value: object, *, name: str) -> Mapping[str, object]:
    """Require a JSON object with string keys."""
    if not isinstance(value, Mapping):
        raise FigureError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _as_int(mapping: Mapping[str, object], key: str, *, name: str) -> int:
    """Read an integer from a JSON object, rejecting bools and strings."""
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise FigureError(f"{name}.{key} must be an int, got {value!r}")
    return value


def _as_float(mapping: Mapping[str, object], key: str, *, name: str) -> float:
    """Read a finite float from a JSON object, rejecting bools and strings."""
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FigureError(f"{name}.{key} must be a number, got {value!r}")
    result = float(value)
    if not np.isfinite(result):
        raise FigureError(f"{name}.{key} must be finite, got {result!r}")
    return result


def _as_floats(mapping: Mapping[str, object], key: str, *, name: str) -> tuple[float, ...]:
    """Read a non-empty sequence of finite floats from a JSON object."""
    value = mapping.get(key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FigureError(f"{name}.{key} must be a sequence, got {value!r}")
    result = tuple(float(item) for item in value if isinstance(item, (int, float)))
    if len(result) != len(value) or not result or not all(np.isfinite(result)):
        raise FigureError(f"{name}.{key} must be a non-empty sequence of finite floats")
    return result


def _instance_from_record(record: Mapping[str, object]) -> _Instance:
    """Extract and validate the record fields the figure needs."""
    config = _mapping(record.get("config"), name="record.config")
    return _Instance(
        config=config,
        dataset=_mapping(config.get("dataset"), name="record.config.dataset"),
        target=_mapping(config.get("target"), name="record.config.target"),
        model=_mapping(config.get("model"), name="record.config.model"),
        trainer=_mapping(config.get("trainer"), name="record.config.trainer"),
    )


def _target_summary(target: np.ndarray) -> dict[str, float]:
    """Measure the two modes of a stored target sample.

    EN: The modes are separated by the sign of the first coordinate. `centre` is the mean absolute
    first coordinate, and `sigma` is the average within-mode standard deviation over both axes.
    These are the two values the brief fixes, so they are checked before the figure is drawn.
    CN: 按第一个坐标的符号分离两个模态。`centre` 是第一个坐标绝对值的均值，`sigma` 是两个模态内
    各轴标准差的平均值。这两个值是任务书固定的，画图前先校验。
    """
    left = target[target[:, 0] < 0.0]
    right = target[target[:, 0] >= 0.0]
    if left.size == 0 or right.size == 0:
        raise FigureError("the stored target does not contain both modes")
    centre = 0.5 * (abs(float(left[:, 0].mean())) + abs(float(right[:, 0].mean())))
    sigma = 0.5 * (float(left.std(axis=0).mean()) + float(right.std(axis=0).mean()))
    return {"centre": centre, "sigma": sigma}


def _subsample(array: np.ndarray, count: int) -> np.ndarray:
    """Evenly subsample rows without replacement.

    EN: Used only for the number of points drawn in a panel; the stored array keeps every sample.
    CN: 只用于图中每个面板的画点数；保存的数组保留全部样本。
    """
    if array.shape[0] <= count:
        return array
    indices = np.unique(np.linspace(0, array.shape[0] - 1, count, dtype=int))
    return array[indices]


def _density_grid(
    samples: np.ndarray,
    *,
    limit: float,
    bins: int = 90,
    bandwidth: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a Gaussian KDE of `samples` on a square grid, normalized to its maximum.

    EN: A fixed bandwidth factor makes the target and generated contours comparably smooth even
    though they have different sample counts. The returned density is in `[0, 1]`.
    CN: 固定带宽因子，使目标与生成样本数不同时的等高线平滑程度相近；返回密度归一化到 `[0, 1]`。
    """
    if samples.shape[0] < 2:
        raise FigureError("a KDE needs at least two samples")
    kde = gaussian_kde(samples.T, bw_method=bandwidth)
    grid = np.linspace(-limit, limit, bins)
    xx, yy = np.meshgrid(grid, grid)
    positions = np.vstack([xx.ravel(), yy.ravel()])
    density = kde(positions).reshape(xx.shape)
    peak = float(density.max())
    if not np.isfinite(peak) or peak <= 0.0:
        raise FigureError("the KDE produced a non-positive maximum")
    return xx, yy, density / peak


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="figure for the one-step drifting two-Gaussian toy")
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--seed", type=int, default=0, help="which seed's snapshots to draw")
    args = parser.parse_args(argv)

    records, provenance = load_records(OUT / args.tag / "records.json")
    if not records:
        raise FigureError("records.json has no rows")
    seeds = sorted({int(record["draw"]) for record in records})
    if args.seed not in seeds:
        raise FigureError(f"seed {args.seed} is not in {seeds}")
    record = next(row for row in records if int(row["draw"]) == args.seed)
    fields = _instance_from_record(record)

    checkpoint_config = fields.config
    dataset = fields.dataset
    target_cfg = fields.target
    model = fields.model
    trainer = fields.trainer
    snapshot_samples = _as_int(checkpoint_config, "snapshot_samples", name="config")
    eval_samples = _as_int(checkpoint_config, "eval_samples", name="config")
    total_steps = _as_int(checkpoint_config, "steps", name="config")
    source_init = checkpoint_config.get("source_init")
    if source_init != "gaussian":
        raise FigureError(
            "this figure is the Gaussian-source toy; rerun the study with "
            f"--source-init gaussian (record has {source_init!r})"
        )
    field_config = _mapping(trainer.get("field_config"), name="trainer.field_config")
    field_class = field_config.get("kind")
    if field_class != "laplacian" or field_config.get("normalization") != "joint":
        raise FigureError(
            "F15 is the Laplacian joint-field toy; the Gaussian comparison uses "
            f"field_compare.py (record has field_config={field_config!r})"
        )
    centre = _as_float(target_cfg, "centre", name="target")
    base_sigma = _as_float(target_cfg, "base_sigma", name="target")
    noise = _as_float(target_cfg, "noise", name="target")
    effective_sigma = _as_float(target_cfg, "effective_sigma", name="target")
    temperatures = _as_floats(field_config, "temperatures", name="field_config")

    snapshot_path = OUT / args.tag / f"snapshots_seed{args.seed}.npz"
    if not snapshot_path.is_file():
        raise FigureError(f"missing snapshot file for seed {args.seed}: {snapshot_path}")
    payload = np.load(snapshot_path)
    steps = np.asarray(payload["steps"], dtype=np.int64)
    losses = np.asarray(payload["losses"], dtype=np.float64)
    samples = np.asarray(payload["samples"], dtype=np.float64)
    target = np.asarray(payload["target"], dtype=np.float64)
    snapshot_seed = int(payload["seed"])
    if snapshot_seed != args.seed:
        raise FigureError(f"snapshot seed {snapshot_seed} does not match --seed {args.seed}")
    if samples.shape != (len(steps), snapshot_samples, 2):
        raise FigureError(
            f"snapshot samples have shape {samples.shape}, expected "
            f"({len(steps)}, {snapshot_samples}, 2)"
        )

    measured = _target_summary(target)
    check_values(FIGURE_NAME, measured, EXPECTED_TARGET, tol=0.01)

    apply_style()
    ncols = 3
    nrows = int(math.ceil(len(steps) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.0, 1.95 * nrows + 1.0), squeeze=False)
    flat = axes.ravel()
    limit = float(
        max(
            3.2,
            np.quantile(np.abs(samples), 0.999),
            np.quantile(np.abs(target), 0.999),
        )
    )
    limit = math.ceil(limit * 10.0) / 10.0
    target_plot = _subsample(target, TARGET_PLOT_POINTS)
    target_xx, target_yy, target_density = _density_grid(target_plot, limit=limit)
    levels = (0.2, 0.45, 0.7)

    for index, (step, loss) in enumerate(zip(steps, losses, strict=True)):
        ax = flat[index]
        ax.contour(
            target_xx,
            target_yy,
            target_density,
            levels=levels,
            colors=colour("target"),
            linewidths=0.7,
            linestyles="--",
            alpha=0.9,
        )
        generated = samples[index]
        generated_xx, generated_yy, generated_density = _density_grid(generated, limit=limit)
        ax.contour(
            generated_xx,
            generated_yy,
            generated_density,
            levels=levels,
            colors=colour("drift"),
            linewidths=0.9,
        )
        if np.isfinite(loss):
            ax.set_title(f"step {int(step)}   loss {loss:.2e}", fontsize=8.5, pad=3.0)
        else:
            ax.set_title(f"step {int(step)}   initial", fontsize=8.5, pad=3.0)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.set_xticks((-3.0, 0.0, 3.0))
        ax.set_yticks((-3.0, 0.0, 3.0))
        ax.tick_params(labelsize=7)
        if index < (nrows - 1) * ncols:
            ax.tick_params(labelbottom=False)
        if index >= (nrows - 1) * ncols:
            ax.set_xlabel("$x_1$")
        if index % ncols == 0:
            ax.set_ylabel("$x_2$")

    for ax in flat[len(steps) :]:
        ax.axis("off")

    handles = [
        Line2D([], [], linestyle="--", color=colour("target"), label="target p"),
        Line2D([], [], linestyle="-", color=colour("drift"), label="generated q"),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.94),
        ncol=2,
        frameon=False,
        fontsize=8,
    )

    experiment = (
        "A residual MLP generator is trained from standard Gaussian noise to a two-Gaussian "
        "target with the kernel drifting loss; the panels show one seed at the stored training "
        "steps."
    )
    comparing = (
        "Orange contours are one-step samples from the evaluation EMA; dashed slate contours are "
        "the target density, repeated in each panel; the same noise draws are reused at every step."
    )
    config_text = (
        f"Target: two isotropic Gaussians at (-{centre:g}, 0) and ({centre:g}, 0), base sigma "
        f"{base_sigma:g} plus additive jitter {noise:g} (effective sigma {effective_sigma:.2f}); "
        f"generator MLP, width {_as_int(model, 'hidden', name='model')}, "
        f"{_as_int(model, 'depth', name='model')} hidden layers; batch "
        f"{_as_int(trainer, 'batch_size', name='trainer')}, "
        f"{_as_int(trainer, 'n_pos', name='trainer')} positives, temperature "
        f"{', '.join(f'{value:g}' for value in temperatures)}, "
        f"Adam {_as_float(trainer, 'lr', name='trainer'):g}, {total_steps} steps, seed {args.seed}."
    )
    add_title(
        fig,
        "Two-Gaussian drifting snapshots",
        "One-step generated contours during training, target dashed",
        axes_left=0.06,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.80, bottom=0.27, wspace=0.08, hspace=0.28)
    add_footer(
        fig,
        experiment=experiment,
        comparing=comparing,
        config=config_text,
        axes_left=0.06,
        axes_right=0.985,
        labelled=False,
    )
    png = save(fig, FIGURE_NAME)
    print_caption(
        FIGURE_NAME,
        experiment=experiment,
        comparing=comparing,
        config=config_text,
    )

    rows: list[list[object]] = []
    for index, step in enumerate(steps):
        generated = samples[index]
        for x1, x2 in generated:
            rows.append([int(step), "generated", float(x1), float(x2)])
        for x1, x2 in target_plot:
            rows.append([int(step), "target", float(x1), float(x2)])
    csv_path, caption_path = write_metadata(
        FIGURE_NAME,
        caption={
            "axes": (
                "Each panel: x1 and x2 in data units, equal aspect, shared limits; one panel per "
                "training step, labelled with the step and the training loss; contour lines are "
                "density levels, not sample points."
            ),
            "instance": (
                f"gaussian_mixture, modes={_as_int(target_cfg, 'modes', name='target')}, d=2, "
                f"centres (-{centre:g}, 0) and ({centre:g}, 0), base sigma {base_sigma:g} plus "
                f"additive jitter {noise:g} (effective sigma {effective_sigma:.2f}), "
                f"n_train={_as_int(dataset, 'n_train', name='dataset')}; evaluation sample "
                f"{eval_samples}; seed {args.seed}."
            ),
            "methods": (
                "One-step drifting (DriftTrainer) with identity features; the target is a fresh "
                "reference sample. Contours for both distributions are Gaussian KDEs of the "
                "stored samples."
            ),
            "config": (
                f"Residual MLP with zero-initialized output layer, width "
                f"{_as_int(model, 'hidden', name='model')}, "
                f"{_as_int(model, 'depth', name='model')} hidden layers; batch "
                f"{_as_int(trainer, 'batch_size', name='trainer')}, positives "
                f"{_as_int(trainer, 'n_pos', name='trainer')}, temperatures "
                f"{', '.join(f'{value:g}' for value in temperatures)}, "
                f"Adam {_as_float(trainer, 'lr', name='trainer'):g}, {total_steps} steps; seeds "
                f"{', '.join(str(value) for value in seeds)}; panels use seed {args.seed}."
            ),
            "sources": (
                f"experiments/out/one_step/drifting_two_gaussians/{args.tag}/records.json and "
                f"snapshots_seed{args.seed}.npz, generated by the study; both are git-ignored and "
                "not durable."
            ),
            "conventions": (
                "Solid orange contours are a Gaussian KDE of generated EMA samples; dashed slate "
                "contours are a Gaussian KDE of the target sample, repeated in every panel; the "
                "contour levels are 0.2, 0.45 and 0.7 of each density's maximum, with a fixed KDE "
                "bandwidth factor of 0.15; the same noise draws are reused at every step; "
                f"{snapshot_samples} generated and {target_plot.shape[0]} target points are used "
                "per panel, the target evenly subsampled from the stored array; the CSV rows are "
                "those points; loss is the training-batch mean squared drift, and step 0 has no "
                "loss value."
            ),
        },
        header=["step", "series", "x1", "x2"],
        rows=rows,
    )
    print(f"saved {png}")
    print(f"saved {csv_path} and {caption_path}")
    print(f"provenance keys: {', '.join(sorted(provenance))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
