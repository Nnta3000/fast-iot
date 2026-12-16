"""
EN: **Plot the MNIST classifier re-scoring metrics.**

    Reads `classifier_rescore.json` and writes a three-panel figure (classifier-feature
    Fréchet distance, top-1 class coverage, mean confidence) with raw and EMA sample series,
    one CSV row per plotted value, and a caption file.

CN: **绘制 MNIST 分类器重新评分指标。** 读取 `classifier_rescore.json`，写出三联图（分类器特征
    Fréchet 距离、top-1 类别覆盖率、平均置信度），包含 raw 与 EMA 样本序列、每个绘制值的 CSV 行
    以及 caption 文件。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.plot_classifier_rescore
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
WEIGHTINGS: tuple[str, ...] = ("raw", "ema")


@dataclass(frozen=True)
class Point:
    """One arm/seed/weighting classifier metric reading."""

    arm: str
    seed: int
    weighting: str
    feature_frechet: float
    class_coverage: float
    class_coverage_5pct: float
    mean_confidence: float


@dataclass(frozen=True)
class ClassifierSummary:
    """Classifier metadata and floor/target references."""

    feature_dim: int
    epochs: int
    test_accuracy: float
    seed_count: int
    floor_fids: tuple[float, ...]
    floor_confidence: tuple[float, ...]
    floor_coverage: tuple[float, ...]
    target_confidence: tuple[float, ...]
    target_coverage: tuple[float, ...]


def _number(value: object, *, name: str) -> float:
    """EN: validate a JSON number. CN: 校验 JSON 数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def _load() -> tuple[ClassifierSummary, list[Point]]:
    """EN: read and validate classifier_rescore.json. CN: 读取并校验 classifier_rescore.json。"""
    path = OUT / "classifier_rescore.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run rescore_classifier first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain an object")
    classifier = payload.get("classifier")
    floors = payload.get("floors")
    targets = payload.get("targets")
    records = payload.get("records")
    if (
        not isinstance(classifier, dict)
        or not isinstance(floors, list)
        or not isinstance(targets, list)
        or not isinstance(records, list)
    ):
        raise TypeError(f"{path} is missing classifier/floors/targets/records")
    floor_fids: list[float] = []
    floor_confidence: list[float] = []
    floor_coverage: list[float] = []
    for floor in floors:
        if not isinstance(floor, dict):
            raise TypeError(f"{path} has a non-object floor")
        floor_fids.append(
            _number(floor.get("feature_frechet"), name="floor.feature_frechet")
        )
        floor_confidence.append(
            _number(floor.get("mean_confidence"), name="floor.mean_confidence")
        )
        floor_coverage.append(
            _number(floor.get("class_coverage"), name="floor.class_coverage")
        )
    target_confidence: list[float] = []
    target_coverage: list[float] = []
    for target in targets:
        if not isinstance(target, dict):
            raise TypeError(f"{path} has a non-object target")
        target_confidence.append(
            _number(target.get("mean_confidence"), name="target.mean_confidence")
        )
        target_coverage.append(
            _number(target.get("class_coverage"), name="target.class_coverage")
        )
    points: list[Point] = []
    for record in records:
        if not isinstance(record, dict):
            raise TypeError(f"{path} has a non-object record")
        arm = record.get("arm")
        seed = record.get("draw")
        weighting = record.get("weighting")
        metrics = record.get("metrics")
        if (
            not isinstance(arm, str)
            or not isinstance(seed, int)
            or not isinstance(weighting, str)
            or not isinstance(metrics, dict)
        ):
            raise TypeError(f"{path} has a malformed record")
        points.append(
            Point(
                arm=arm,
                seed=seed,
                weighting=weighting,
                feature_frechet=_number(
                    metrics.get("feature_frechet"), name=f"{arm}.feature_frechet"
                ),
                class_coverage=_number(
                    metrics.get("class_coverage"), name=f"{arm}.class_coverage"
                ),
                class_coverage_5pct=_number(
                    metrics.get("class_coverage_5pct"),
                    name=f"{arm}.class_coverage_5pct",
                ),
                mean_confidence=_number(
                    metrics.get("mean_confidence"), name=f"{arm}.mean_confidence"
                ),
            )
        )
    summary = ClassifierSummary(
        feature_dim=int(classifier["feature_dim"]),
        epochs=int(classifier["epochs"]),
        test_accuracy=_number(classifier.get("test_accuracy"), name="test_accuracy"),
        seed_count=len({point.seed for point in points}),
        floor_fids=tuple(floor_fids),
        floor_confidence=tuple(floor_confidence),
        floor_coverage=tuple(floor_coverage),
        target_confidence=tuple(target_confidence),
        target_coverage=tuple(target_coverage),
    )
    return summary, points


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    OUT = args.out
    summary, points = _load()
    present = [arm for arm in ARM_NAMES if any(point.arm == arm for point in points)]
    if not present:
        raise SystemExit("no classifier-rescore records found")
    panels = (
        (
            "feature_frechet",
            "Classifier-feature Frechet distance (log scale)",
            "log",
            "feature_frechet",
            np.mean(summary.floor_fids),
            "real-vs-real feature FID floor",
        ),
        (
            "class_coverage",
            "Top-1 class coverage (fraction of 10 classes)",
            "linear",
            "class_coverage",
            np.mean(summary.floor_coverage),
            "real-vs-real coverage floor",
        ),
        (
            "mean_confidence",
            "Mean classifier confidence (max softmax)",
            "linear",
            "mean_confidence",
            np.mean(summary.target_confidence),
            "real target mean confidence",
        ),
    )
    x = np.arange(len(present), dtype=np.float64)
    width = 0.36
    colors = {"raw": "#4C72B0", "ema": "#DD8452"}
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), sharex=True)
    csv_rows: list[list[object]] = []
    for axis, (attr, ylabel, scale, metric_name, reference, reference_label) in zip(
        axes, panels, strict=True
    ):
        for weight_index, weighting in enumerate(WEIGHTINGS):
            means: list[float] = []
            stds: list[float] = []
            for arm in present:
                values = sorted(
                    (
                        getattr(point, attr)
                        for point in points
                        if point.arm == arm and point.weighting == weighting
                    )
                )
                array = np.asarray(values, dtype=np.float64)
                if array.size == 0:
                    means.append(np.nan)
                    stds.append(np.nan)
                    continue
                means.append(float(array.mean()))
                stds.append(float(array.std()))
                for point in points:
                    if point.arm == arm and point.weighting == weighting:
                        csv_rows.append(
                            [
                                arm,
                                weighting,
                                point.seed,
                                metric_name,
                                "seed",
                                float(getattr(point, attr)),
                            ]
                        )
                csv_rows.append(
                    [arm, weighting, "mean", metric_name, "mean", float(array.mean())]
                )
                csv_rows.append(
                    [arm, weighting, "std", metric_name, "std", float(array.std())]
                )
            offset = -width / 2.0 if weight_index == 0 else width / 2.0
            # EN: position raw on the left and EMA on the right of each arm tick.
            # CN: 每个臂刻度左侧放 raw，右侧放 EMA。
            axis.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=2.5,
                color=colors[weighting],
                alpha=0.85,
                label=f"{weighting.upper() if weighting == 'ema' else 'raw'} samples",
            )
        if scale == "log":
            axis.set_yscale("log")
            floor_value = reference
            for value in summary.floor_fids:
                csv_rows.append(
                    ["floor", "real", "mean", metric_name, "seed", float(value)]
                )
            axis.axhline(
                floor_value,
                color="black",
                linestyle="--",
                linewidth=1.0,
                label=reference_label,
            )
        elif metric_name == "class_coverage":
            axis.axhline(
                reference,
                color="black",
                linestyle="--",
                linewidth=1.0,
                label=reference_label,
            )
            for value in summary.floor_coverage:
                csv_rows.append(
                    ["floor", "real", "mean", metric_name, "seed", float(value)]
                )
        else:
            axis.axhline(
                reference,
                color="black",
                linestyle="--",
                linewidth=1.0,
                label=reference_label,
            )
            for value in summary.target_confidence:
                csv_rows.append(
                    ["target", "real", "mean", metric_name, "seed", float(value)]
                )
        if metric_name == "class_coverage":
            axis.set_ylim(0.0, 1.05)
        if metric_name == "mean_confidence":
            axis.set_ylim(0.0, 1.05)
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xticklabels(present, rotation=32, ha="right", fontsize=8)
        axis.grid(True, axis="y", which="both", alpha=0.25, linewidth=0.5)
        axis.legend(fontsize=7, loc="best")
    fig.suptitle(
        "MNIST classifier re-scoring", x=0.01, y=0.985, ha="left", fontsize=13
    )
    fig.text(
        0.01,
        0.925,
        f"MNIST 28x28, identity pixels; small CNN classifier (64-d penultimate features, "
        f"test accuracy {summary.test_accuracy:.4f}, {summary.epochs} epochs); "
        f"2 048 samples per arm/seed; raw and EMA samples; {summary.seed_count} seeds; "
        "bars mean ± std over seeds; log feature-FID axis.",
        ha="left",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.895))
    png = OUT / "mnist_classifier_metrics.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / "mnist_classifier_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "weighting", "seed", "metric", "statistic", "value"])
        writer.writerows(csv_rows)

    caption_path = OUT / "mnist_classifier_metrics_caption.md"
    caption_lines = [
        "# MNIST classifier re-scoring",
        "",
        "- X axis: arms in run order (categorical).",
        "- Y axes: classifier-feature Fréchet distance (unitless, log scale), top-1 class",
        "  coverage (fraction of the 10 MNIST classes predicted at least once), mean",
        "  max-softmax confidence (unitless, 0 to 1).",
        "- Instance: generated samples from the existing MNIST grid (`samples_*.npz`, 2 048",
        "  samples per arm/seed); real reference is the seed's 2 048-image eval sample.",
        f"- Classifier: two 3x3 conv layers (16/32 channels, ReLU, max-pool) + 64-d ReLU",
        f"  penultimate layer + 10-way linear head; trained on MNIST train 60k for",
        f"  {summary.epochs} epochs, Adam 1e-3, batch 256, seed 0; test-split accuracy",
        f"  {summary.test_accuracy:.4f}. Feature Fréchet uses the 64-d penultimate features.",
        f"- Seeds: {summary.seed_count}; raw and EMA sample arrays are both scored for every arm.",
        "- Bars: mean across seeds; error bars: population std; black dashed line: mean",
        "  real-vs-real feature-FID floor (left), real floor coverage (middle), or real target",
        "  mean confidence (right).",
        "- Sources: `classifier_rescore.json` in this directory (git-ignored, regenerated",
        "  from `rescore_classifier.py`); classifier checkpoint `mnist_classifier.pt`.",
        "",
    ]
    caption_path.write_text("\n".join(caption_lines), encoding="utf-8")
    print("\n".join(caption_lines))
    for path in (png, csv_path, caption_path):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
