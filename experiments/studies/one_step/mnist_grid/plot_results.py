"""
EN: **Plot the MNIST grid sample images and pixel-metric summary.**

    Reads `records.json` and `samples_*.npz` from the study output directory and writes:
    - `mnist_samples_grid.png`: 10 EMA samples per arm plus a target row (seed 0);
    - `mnist_metrics.png`: RBF MMD and identity-pixel FID per arm with seed scatter and floors;
    - one long-format CSV per figure, plus caption Markdown files.

CN: **绘制 MNIST 网格的样本图与像素指标摘要。** 读取研究输出目录中的 `records.json` 与
    `samples_*.npz`，写出：
    - `mnist_samples_grid.png`：每臂 10 个 EMA 样本加一行目标样本（seed 0）；
    - `mnist_metrics.png`：每臂 RBF MMD 与恒等像素 FID 的 seed 散点和目标对目标底线；
    - 每张图一份长表 CSV 与 caption Markdown 文件。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.plot_results
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from jaxtyping import Float

OUT: Path = Path("experiments/out/one_step/mnist_grid")
ARM_NAMES: tuple[str, ...] = (
    "Drift",
    "pMF",
    "MeanFlowDrift",
    "IntermediateDrift",
    "IntermediateMultiDrift",
    "pMF+Drift",
    "pMF+IntermediateDrift",
    "pMF+IntermediateMultiDrift",
)
SAMPLE_SEED: int = 0
SAMPLES_PER_ROW: int = 10


@dataclass(frozen=True)
class SeedRecord:
    """One arm/seed reading from `records.json`."""

    arm: str
    seed: int
    lr: float
    steps: int
    mmd_ema: float
    mmd_raw: float
    mmd_floor: float
    fid_ema: float
    fid_raw: float
    fid_floor: float
    train_seconds: float


def _number(value: object, *, name: str) -> float:
    """EN: validate a JSON number. CN: 校验 JSON 数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def _steps_text(records: list[SeedRecord]) -> str:
    """EN: format the recorded step count for figure text. CN: 将记录的步数格式化为图注文本。"""
    steps = sorted({record.steps for record in records})
    if len(steps) == 1:
        return f"{steps[0]:,}".replace(",", " ")
    return "/".join(f"{value:,}".replace(",", " ") for value in steps)


def _load_records() -> list[SeedRecord]:
    """EN: read and validate per-seed records. CN: 读取并校验逐 seed 记录。"""
    path = OUT / "records.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; rerun the grid first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain an object")
    rows = payload.get("records")
    if not isinstance(rows, list):
        raise TypeError(f"{path} has no records list")
    result: list[SeedRecord] = []
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError(f"{path} has a non-object record")
        arm = row.get("arm")
        if not isinstance(arm, str):
            raise TypeError(f"{path} record lacks a string arm")
        draw = row.get("draw")
        if not isinstance(draw, int) or isinstance(draw, bool):
            raise TypeError(f"{path} record {arm!r} lacks an int draw")
        config = row.get("config")
        if not isinstance(config, dict):
            raise TypeError(f"{path} record {arm!r} lacks a config object")
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            raise TypeError(f"{path} record {arm!r} lacks a metrics object")
        lr = _number(config.get("lr"), name=f"{arm}.lr")
        raw_steps = config.get("steps")
        if isinstance(raw_steps, bool) or not isinstance(raw_steps, int):
            raise TypeError(f"{arm}.steps must be an int, got {raw_steps!r}")
        result.append(
            SeedRecord(
                arm=arm,
                seed=draw,
                lr=lr,
                steps=raw_steps,
                mmd_ema=_number(metrics.get("mmd_ema"), name=f"{arm}.mmd_ema"),
                mmd_raw=_number(metrics.get("mmd_raw"), name=f"{arm}.mmd_raw"),
                mmd_floor=_number(metrics.get("mmd_floor"), name=f"{arm}.mmd_floor"),
                fid_ema=_number(metrics.get("pixel_fid_ema"), name=f"{arm}.pixel_fid_ema"),
                fid_raw=_number(metrics.get("pixel_fid_raw"), name=f"{arm}.pixel_fid_raw"),
                fid_floor=_number(
                    metrics.get("pixel_fid_floor"), name=f"{arm}.pixel_fid_floor"
                ),
                train_seconds=_number(
                    metrics.get("train_seconds"), name=f"{arm}.train_seconds"
                ),
            )
        )
    return result


def _sample_path(arm: str, seed: int, lr: float) -> Path:
    """EN: locate the saved samples file for one arm/seed/lr. CN: 定位一个臂/seed/lr 的样本文件。"""
    tag = arm.replace("+", "_")
    return OUT / f"samples_{tag}__seed{seed}__lr{lr:g}.npz"


def _load_samples(
    arm: str, seed: int, lr: float
) -> tuple[Float[np.ndarray, "n d"], Float[np.ndarray, "n d"]]:
    """EN: load raw-weight and target pixels for one arm. CN: 读取一个臂的 raw 权重与目标像素。"""
    path = _sample_path(arm, seed, lr)
    if not path.is_file():
        raise SystemExit(f"missing {path}; rerun the grid first")
    payload = np.load(path)
    raw = np.asarray(payload["raw"], dtype=np.float64)
    target = np.asarray(payload["target"], dtype=np.float64)
    return raw, target


def _plot_samples(records: list[SeedRecord]) -> tuple[Path, Path, Path]:
    """EN: draw the sample image grid and its CSV/caption. CN: 绘制样本图及其 CSV/caption。"""
    rows: list[tuple[str, np.ndarray]] = []
    target: np.ndarray | None = None
    for arm in ARM_NAMES:
        matches = [
            record
            for record in records
            if record.arm == arm and record.seed == SAMPLE_SEED
        ]
        if not matches:
            continue
        record = matches[0]
        raw, arm_target = _load_samples(arm, record.seed, record.lr)
        if target is None:
            target = arm_target
            rows.append(("target", target))
        rows.append((arm, raw))
    if not rows:
        raise SystemExit("no sample files found; run the grid first")
    fig_height = len(rows) * 1.15
    fig, axes = plt.subplots(
        len(rows),
        SAMPLES_PER_ROW,
        figsize=(SAMPLES_PER_ROW * 1.05, fig_height),
    )
    for row_index, (name, pixels) in enumerate(rows):
        for column in range(SAMPLES_PER_ROW):
            axis = axes[row_index, column]
            axis.imshow(pixels[column].reshape(28, 28), cmap="gray", vmin=-1.0, vmax=1.0)
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_title(name, loc="left", fontsize=8)
    fig.suptitle(
        "MNIST one-step sample grids",
        x=0.01,
        y=1.0 - 0.12 / fig_height,
        ha="left",
        va="top",
        fontsize=13,
    )
    fig.text(
        0.01,
        1.0 - 0.38 / fig_height,
        "MNIST 28x28, identity pixels; 128x3 SiLU MLP; batch 256; "
        f"{_steps_text(records)} steps; Adam 1e-3; seed {SAMPLE_SEED}; "
        "raw-weight samples, 10 per arm.",
        ha="left",
        va="top",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 1.0 - 0.62 / fig_height))
    png = OUT / "mnist_samples_grid.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / "mnist_samples_grid.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "sample_index", "seed", "source"])
        for name, _pixels in rows:
            for column in range(SAMPLES_PER_ROW):
                writer.writerow(
                    [
                        name,
                        column,
                        "target" if name == "target" else SAMPLE_SEED,
                        "target" if name == "target" else "raw",
                    ]
                )

    caption_path = OUT / "mnist_samples_grid_caption.md"
    caption_lines = [
        "# MNIST one-step sample grids",
        "",
        "- Grid: 10 columns of 28x28 grayscale images; rows are target (MNIST eval)",
        "  followed by the eight arms in run order: Drift, pMF, MeanFlowDrift,",
        "  IntermediateDrift, IntermediateMultiDrift, pMF+Drift, pMF+IntermediateDrift,",
        "  pMF+IntermediateMultiDrift.",
        "- Values: pixels in [-1, 1], displayed with gray colormap vmin=-1, vmax=1.",
        "- Instance: `mnist` eval split; seed 0 for samples.",
        f"- Config: 128-wide 3-hidden-layer SiLU MLP; batch 256; {_steps_text(records)} steps; "
        "Adam 1e-3;",
        "  identity-pixel drift features; raw-weight samples at (r=0, t=1); 2 048 eval samples/seed.",
        "- Sources: `samples_*.npz` and `records.json` in this directory (git-ignored,",
        "  regenerated from `experiments/studies/one_step/mnist_grid/run.py`).",
        "- Conventions: each cell is one distinct sample drawn with the seed-0 generator;",
        "  no cherry-picking.",
        "",
    ]
    caption_path.write_text("\n".join(caption_lines), encoding="utf-8")
    print("\n".join(caption_lines))
    return png, csv_path, caption_path


def _plot_metrics(records: list[SeedRecord]) -> tuple[Path, Path, Path]:
    """EN: draw the per-arm pixel-metric summary for raw and EMA weights.
    CN: 绘制 raw 与 EMA 权重的逐臂像素指标摘要图。"""
    present = [arm for arm in ARM_NAMES if any(r.arm == arm for r in records)]
    if not present:
        raise SystemExit("no records found; run the grid first")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0))
    panels = (
        ("mmd_raw", "mmd_ema", "mmd_floor", "RBF MMD (log scale)", "rbf_mmd"),
        (
            "fid_raw",
            "fid_ema",
            "fid_floor",
            "Identity-pixel FID (log scale)",
            "pixel_fid",
        ),
    )
    x = np.arange(len(present), dtype=np.float64)
    width = 0.36
    colors = {"raw": "#4C72B0", "ema": "#DD8452"}
    csv_rows: list[list[object]] = []
    for axis, (raw_attr, ema_attr, floor_attr, ylabel, metric_name) in zip(
        axes, panels, strict=True
    ):
        floors: list[float] = []
        for weight_index, (weighting, attr) in enumerate(
            (("raw", raw_attr), ("ema", ema_attr))
        ):
            means: list[float] = []
            stds: list[float] = []
            for arm in present:
                arm_records = sorted(
                    (record for record in records if record.arm == arm),
                    key=lambda record: record.seed,
                )
                values = np.asarray(
                    [getattr(record, attr) for record in arm_records], dtype=np.float64
                )
                means.append(float(values.mean()))
                stds.append(float(values.std()))
                for record in arm_records:
                    csv_rows.append(
                        [
                            arm,
                            weighting,
                            record.seed,
                            metric_name,
                            "seed",
                            float(getattr(record, attr)),
                        ]
                    )
                csv_rows.append(
                    [arm, weighting, "mean", metric_name, "mean", means[-1]]
                )
                csv_rows.append(
                    [arm, weighting, "std", metric_name, "std", stds[-1]]
                )
            offset = -width / 2.0 if weight_index == 0 else width / 2.0
            axis.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=2.5,
                color=colors[weighting],
                alpha=0.85,
                label=f"{'Raw' if weighting == 'raw' else 'EMA'} samples",
            )
        for record in records:
            floors.append(float(getattr(record, floor_attr)))
            csv_rows.append(
                [
                    "floor",
                    "real",
                    record.seed,
                    metric_name,
                    "seed",
                    float(getattr(record, floor_attr)),
                ]
            )
        axis.axhline(
            float(np.mean(floors)),
            color="black",
            linestyle="--",
            linewidth=1.0,
            label="target-to-target floor",
        )
        axis.set_yscale("log")
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xticklabels(present, rotation=30, ha="right", fontsize=8)
        axis.grid(True, axis="y", which="both", alpha=0.25, linewidth=0.5)
        axis.legend(fontsize=7, loc="best")
    fig.suptitle(
        "MNIST pixel-space metrics", x=0.01, y=0.985, ha="left", fontsize=13
    )
    n_seeds = sorted({record.seed for record in records})
    seed_text = ", ".join(str(seed) for seed in n_seeds)
    fig.text(
        0.01,
        0.925,
        "MNIST 28x28, identity pixels; 128x3 SiLU MLP; batch 256; "
        f"{_steps_text(records)} steps; Adam 1e-3; seeds {seed_text}; "
        "2 048 eval samples/seed; raw and EMA weights; log y-axis.",
        ha="left",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.895))
    png = OUT / "mnist_metrics.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / "mnist_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "weighting", "seed", "metric", "statistic", "value"])
        writer.writerows(csv_rows)

    caption_path = OUT / "mnist_metrics_caption.md"
    caption_lines = [
        "# MNIST pixel-space metrics",
        "",
        "- X axis: arms in run order (categorical).",
        "- Y axes: RBF-kernel MMD and identity-pixel Frechet distance (unitless, log scale).",
        "- Instance: `mnist` train 60k / eval 10k; 2 048 target samples per seed;",
        "  real-vs-real floor from two disjoint train draws per seed.",
        "- Config: identity pixels; 128-wide 3-hidden-layer SiLU MLP; batch 256;",
        f"  {_steps_text(records)} steps; Adam 1e-3; raw-pixel uniform drift loss; paper-default",
        f"  pMF/drift time samplers; seeds {seed_text}.",
        "- Bars: mean across seeds; error bars: population std; blue = raw weights,",
        "  orange = EMA weights; dashed black line = mean target-to-target floor.",
        "- Raw weights are the primary short-run report; both are logged.",
        "- RBF MMD bandwidth is fixed from the seed's real-vs-real floor sample and reused",
        "  for every arm of that seed; values are not adaptive per generated sample.",
        "- Sources: `records.json` in this directory (git-ignored, regenerated from",
        "  `experiments/studies/one_step/mnist_grid/run.py`).",
        "",
    ]
    caption_path.write_text("\n".join(caption_lines), encoding="utf-8")
    print("\n".join(caption_lines))
    return png, csv_path, caption_path

def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    records = _load_records()
    sample_outputs = _plot_samples(records)
    metric_outputs = _plot_metrics(records)
    for path in (*sample_outputs, *metric_outputs):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
