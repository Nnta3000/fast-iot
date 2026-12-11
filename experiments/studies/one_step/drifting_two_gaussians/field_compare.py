"""
EN: **First field comparison: evaluate the score at `x` versus at `z = x + sigma * epsilon`.**

    Both arms use the same Gaussian kernel, one sigma, separate positive/negative softmaxes,
    same-batch negatives and diagonal removal. The only difference is the evaluation point. The
    script reads the two training records and snapshot files, prints a paired table, probes the
    two fields directly on the step-0 and final generated batches, and writes a study-local
    contour comparison (not a paper figure).

CN: **首次场比较：在 `x` 处与在 `z = x + sigma * epsilon` 处计算分数。** 两个臂使用相同的高斯核、
    同一个 sigma、分离的正负 softmax、同批负样本与对角线去除；唯一区别是求值点。脚本读取两份训练记录与
    快照，打印配对表，在初始与最终生成批次上直接探测两个场，并写出一张研究内等高线对比图（不是论文图）。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.drifting_two_gaussians.field_compare \
      --tag-x gaussian --tag-z gaussian_noised --seed 0
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from flow_matching.trainers.drift import GaussianDriftField

OUT: Path = Path("experiments/out/one_step/drifting_two_gaussians")
FIGURE_NAME = "gaussian_x_vs_noised"
PLOT_STEPS: tuple[int, ...] = (0, 500, 10_000)
CONTOUR_LEVELS: tuple[float, ...] = (0.2, 0.45, 0.7)
TARGET_POINTS = 1200
COLOR_X = "#606080"
COLOR_Z = "#ff8020"
COLOR_TARGET = "#202020"


def _load_records(tag: str) -> list[dict]:
    """Read one arm's records."""
    path = OUT / tag / "records.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the arm with --tag {tag}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not rows:
        raise SystemExit(f"{path} has no records")
    return [dict(row) for row in rows]


def _snapshot(tag: str, seed: int) -> dict[str, np.ndarray]:
    """Read one arm's snapshot arrays."""
    path = OUT / tag / f"snapshots_seed{int(seed)}.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    payload = np.load(path)
    return {key: np.asarray(payload[key]) for key in payload.files}


def _metric(record: Mapping[str, object], key: str) -> float:
    """Read one scalar metric from a record."""
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping) or key not in metrics:
        raise SystemExit(f"record has no metric {key!r}")
    return float(metrics[key])


def _as_float(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SystemExit(f"{name} must be a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise SystemExit(f"{name} must be finite, got {result!r}")
    return result


def _field_config(record: Mapping[str, object]) -> Mapping[str, object]:
    """Read the frozen field config from a record."""
    config = record.get("config")
    if not isinstance(config, Mapping):
        raise SystemExit("record has no config")
    trainer = config.get("trainer")
    if not isinstance(trainer, Mapping):
        raise SystemExit("record config has no trainer")
    field = trainer.get("field_config")
    if not isinstance(field, Mapping):
        raise SystemExit(f"record has no field_config, got {field!r}")
    return field


def _temperature(record: Mapping[str, object]) -> float:
    field = _field_config(record)
    kind = field.get("kind")
    if kind == "gaussian":
        return _as_float(field.get("sigma"), name="sigma")
    if kind == "laplacian":
        temperatures = field.get("temperatures")
        if not isinstance(temperatures, (list, tuple)) or len(temperatures) != 1:
            raise SystemExit(f"expected one temperature, got {temperatures!r}")
        return _as_float(temperatures[0], name="temperature")
    raise SystemExit(f"unknown field kind {kind!r}")


def _field_of_record(record: Mapping[str, object]) -> str:
    """Read the field name from a record."""
    field = _field_config(record)
    kind = field.get("kind")
    if kind == "gaussian":
        return "gaussian_noised" if field.get("noised") else "gaussian"
    if kind == "laplacian":
        return "laplacian"
    raise SystemExit(f"unknown field kind {kind!r}")


def _config_without_field(record: Mapping[str, object]) -> Mapping[str, object]:
    """Copy a record config with only the Gaussian `noised` switch removed."""
    config = record.get("config")
    if not isinstance(config, Mapping):
        raise SystemExit("record has no config")
    cleaned = copy.deepcopy(dict(config))
    trainer = cleaned.get("trainer")
    if isinstance(trainer, dict):
        field = trainer.get("field_config")
        if isinstance(field, dict):
            field.pop("noised", None)
    return cleaned


def _density_grid(
    samples: np.ndarray,
    *,
    limit: float,
    bins: int = 90,
    bandwidth: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian KDE on a square grid, normalized to its maximum."""
    kde = gaussian_kde(samples.T, bw_method=bandwidth)
    grid = np.linspace(-limit, limit, bins)
    xx, yy = np.meshgrid(grid, grid)
    density = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    peak = float(density.max())
    if not math.isfinite(peak) or peak <= 0.0:
        raise SystemExit("the KDE produced a non-positive maximum")
    return xx, yy, density / peak


def _subsample(array: np.ndarray, count: int) -> np.ndarray:
    """Evenly subsample rows, keeping a deterministic subset."""
    if array.shape[0] <= count:
        return array
    indices = np.unique(np.linspace(0, array.shape[0] - 1, count, dtype=int))
    return array[indices]


def _probe_field(
    payload: Mapping[str, np.ndarray],
    *,
    seed: int,
    temperature: float,
    step_index: int,
) -> dict[str, float]:
    """Compare the two fields directly on one stored generated batch.

    EN: `x` is the generated batch at the selected snapshot; the positives are the stored target
    sample and the negatives are `x` itself with the diagonal removed. The only difference
    between the two fields is whether the score is evaluated at `x` or at `x + sigma * xi`.
    CN: `x` 是所选快照上的生成批次；正样本是保存的目标样本，负样本是 `x` 本身并去掉对角线。两个场
    唯一的区别是分数在 `x` 还是 `x + sigma * xi` 处求值。
    """
    samples = np.asarray(payload["samples"], dtype=np.float64)
    target = np.asarray(payload["target"], dtype=np.float64)
    x = torch.as_tensor(samples[step_index], dtype=torch.float32)
    pos = torch.as_tensor(target, dtype=torch.float32)
    field_x = GaussianDriftField(sigma=temperature, noised=False)(x, pos, x)
    generator = torch.Generator().manual_seed(int(seed) + 1)
    field_z = GaussianDriftField(sigma=temperature, noised=True)(
        x, pos, x, generator=generator
    )
    norm_x = float(field_x.norm(dim=1).mean())
    norm_z = float(field_z.norm(dim=1).mean())
    difference = field_z - field_x
    diff_norm = float(difference.norm(dim=1).mean())
    cosine = float(
        torch.nn.functional.cosine_similarity(field_x, field_z, dim=1).mean()
    )
    return {
        "step": float(payload["steps"][step_index]),
        "norm_x": norm_x,
        "norm_z": norm_z,
        "norm_ratio": norm_z / max(norm_x, 1e-12),
        "diff_norm": diff_norm,
        "relative_diff": diff_norm / max(norm_x, 1e-12),
        "cosine": cosine,
    }


def _probe_table(
    payload_x: Mapping[str, np.ndarray],
    payload_z: Mapping[str, np.ndarray],
    *,
    seed: int,
    temperature: float,
) -> list[dict[str, float]]:
    """Probe both fields at the first and last stored snapshot."""
    steps = np.asarray(payload_x["steps"], dtype=np.int64)
    if not np.array_equal(steps, np.asarray(payload_z["steps"], dtype=np.int64)):
        raise SystemExit("the two arms have different snapshot steps")
    rows: list[dict[str, float]] = []
    for index in (0, len(steps) - 1):
        row = _probe_field(
            payload_x, seed=seed, temperature=temperature, step_index=index
        )
        rows.append(row)
    return rows


def _summary(records: list[dict], key: str) -> tuple[float, float]:
    values = np.asarray([_metric(record, key) for record in records], dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0


def _paired_difference(
    records_x: list[dict], records_z: list[dict], key: str
) -> tuple[float, float]:
    by_seed_x = {int(record["draw"]): _metric(record, key) for record in records_x}
    by_seed_z = {int(record["draw"]): _metric(record, key) for record in records_z}
    seeds = sorted(set(by_seed_x) & set(by_seed_z))
    if not seeds:
        raise SystemExit("the two arms share no seeds")
    differences = np.asarray(
        [by_seed_z[seed] - by_seed_x[seed] for seed in seeds], dtype=float
    )
    std = float(differences.std(ddof=1)) if differences.size > 1 else 0.0
    return float(differences.mean()), std


def _plot(
    payload_x: Mapping[str, np.ndarray],
    payload_z: Mapping[str, np.ndarray],
    *,
    seed: int,
    step_indices: tuple[int, ...],
    path: Path,
) -> None:
    """Write the study-local 2x3 contour comparison."""
    samples_x = np.asarray(payload_x["samples"], dtype=np.float64)
    samples_z = np.asarray(payload_z["samples"], dtype=np.float64)
    target = np.asarray(payload_x["target"], dtype=np.float64)
    steps = np.asarray(payload_x["steps"], dtype=np.int64)
    limit = float(
        max(3.2, np.quantile(np.abs(samples_x), 0.999), np.quantile(np.abs(samples_z), 0.999))
    )
    limit = math.ceil(limit * 10.0) / 10.0
    target_plot = _subsample(target, TARGET_POINTS)
    target_xx, target_yy, target_density = _density_grid(target_plot, limit=limit)

    fig, axes = plt.subplots(2, len(step_indices), figsize=(3.2 * len(step_indices), 6.2))
    for row, (arm, samples, color) in enumerate(
        (("gaussian at x", samples_x, COLOR_X), ("gaussian noised", samples_z, COLOR_Z))
    ):
        for column, index in enumerate(step_indices):
            ax = axes[row, column]
            ax.contour(
                target_xx,
                target_yy,
                target_density,
                levels=CONTOUR_LEVELS,
                colors=COLOR_TARGET,
                linewidths=0.7,
                linestyles="--",
                alpha=0.7,
            )
            xx, yy, density = _density_grid(samples[index], limit=limit)
            ax.contour(
                xx,
                yy,
                density,
                levels=CONTOUR_LEVELS,
                colors=color,
                linewidths=0.9,
            )
            ax.set_title(f"{arm} · step {int(steps[index])}", fontsize=8.5)
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect("equal")
            ax.set_xticks((-3.0, 0.0, 3.0))
            ax.set_yticks((-3.0, 0.0, 3.0))
            ax.tick_params(labelsize=7)
            if row == 0:
                ax.tick_params(labelbottom=False)
            if column == 0:
                ax.set_ylabel("$x_2$")
            if row == 1:
                ax.set_xlabel("$x_1$")

    handles = [
        Line2D([], [], linestyle="--", color=COLOR_TARGET, label="target p"),
        Line2D([], [], linestyle="-", color=COLOR_X, label="gaussian at x"),
        Line2D([], [], linestyle="-", color=COLOR_Z, label="gaussian noised"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(
        "Gaussian field at x versus noised",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.93,
        "Same kernel, one sigma, separate softmaxes, diagonal removed; "
        f"seed {seed}; contours 0.2/0.45/0.7",
        ha="left",
        fontsize=8.5,
        color="#666666",
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.10, wspace=0.08, hspace=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="compare score-at-x with score-at-z")
    parser.add_argument("--tag-x", default="gaussian")
    parser.add_argument("--tag-z", default="gaussian_noised")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    records_x = _load_records(args.tag_x)
    records_z = _load_records(args.tag_z)
    field_x = _field_of_record(records_x[0])
    field_z = _field_of_record(records_z[0])
    if field_x != "gaussian" or field_z != "gaussian_noised":
        raise SystemExit(
            f"expected gaussian/gaussian_noised records, got {field_x!r}/{field_z!r}"
        )
    if _config_without_field(records_x[0]) != _config_without_field(records_z[0]):
        raise SystemExit("the arms differ in more than field_config.noised")
    temperature_x = _temperature(records_x[0])
    temperature_z = _temperature(records_z[0])
    if not math.isclose(temperature_x, temperature_z):
        raise SystemExit(
            f"the arms use different sigma values: {temperature_x} vs {temperature_z}"
        )
    seeds_x = {int(record["draw"]) for record in records_x}
    seeds_z = {int(record["draw"]) for record in records_z}
    if seeds_x != seeds_z:
        raise SystemExit(f"the arms use different seeds: {sorted(seeds_x)} vs {sorted(seeds_z)}")
    if args.seed not in seeds_x:
        raise SystemExit(f"seed {args.seed} is not present in both arms")

    payload_x = _snapshot(args.tag_x, args.seed)
    payload_z = _snapshot(args.tag_z, args.seed)
    steps = np.asarray(payload_x["steps"], dtype=np.int64)
    step_indices = tuple(int(np.where(steps == wanted)[0][0]) for wanted in PLOT_STEPS)
    output_dir = OUT / "field_compare"
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{FIGURE_NAME}.png"
    _plot(payload_x, payload_z, seed=args.seed, step_indices=step_indices, path=png)

    metrics = (
        "energy_distance",
        "energy_floor",
        "mode_weight_error",
        "within_mode_std",
        "final_loss",
        "drift_norm",
        "train_seconds",
    )
    csv_path = output_dir / f"{FIGURE_NAME}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["field", "seed", *metrics])
        for field, records in (("gaussian", records_x), ("gaussian_noised", records_z)):
            for record in records:
                writer.writerow(
                    [field, int(record["draw"]), *(_metric(record, key) for key in metrics)]
                )

    print(f"\nfield comparison: sigma={temperature_x:g}, seed={args.seed}")
    print(
        f"{'metric':24s} {'gaussian':>22s} {'gaussian_noised':>22s} "
        f"{'delta (noised-clean)':>22s}"
    )
    for key in metrics:
        mean_x, sd_x = _summary(records_x, key)
        mean_z, sd_z = _summary(records_z, key)
        delta, delta_sd = _paired_difference(records_x, records_z, key)
        print(
            f"{key:24s} {mean_x:9.5f} ± {sd_x:8.5f} "
            f"{mean_z:9.5f} ± {sd_z:8.5f} {delta:+10.5f} ± {delta_sd:6.5f}"
        )
    print("\ndirect field probe (same x, pos, neg; only the evaluation point differs):")
    for row in _probe_table(
        payload_x, payload_z, seed=args.seed, temperature=temperature_x
    ):
        print(
            f"  step {int(row['step']):5d}: |V(x)| {row['norm_x']:.4f}, "
            f"|V(z)| {row['norm_z']:.4f}, |V(z)-V(x)| {row['diff_norm']:.4f} "
            f"({row['relative_diff']:.1%} of |V(x)|), cosine {row['cosine']:.4f}"
        )
    print(f"\nsaved {png}")
    print(f"saved {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
