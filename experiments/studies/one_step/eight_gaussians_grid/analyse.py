"""
EN: **Visual and tabular report for the full 8-Gaussians grid.**

    Reads `records.json` and the saved sample arrays and writes a target-vs-generated panel,
    a CSV and a caption file. This is a study-local diagnostic, not a formal paper figure.

CN: **8-Gaussians 完整网格的图表报告。** 读取 `records.json` 与保存的样本数组，写出目标/生成
    对照图、CSV 与说明文件。这是研究内诊断，不是正式论文图。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.eight_gaussians_grid.analyse
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

OUT: Path = Path("experiments/out/one_step/eight_gaussians_grid")
FIGURE: str = "eight_gaussians_grid"
ARMS: tuple[str, ...] = (
    "Drift",
    "MeanFlowDrift",
    "IntermediateDrift",
    "IntermediateMultiDrift",
    "pMF",
    "pMF+Drift",
    "pMF+IntermediateDrift",
    "pMF+IntermediateMultiDrift",
)
COLOR_TARGET = "#606080"
COLOR_GENERATED = "#ff8020"


def _records() -> list[dict[str, object]]:
    """EN: read the study records. CN: 读取研究记录。"""
    path = OUT / "records.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the study first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"{path} has no records")
    return [dict(row) for row in rows if isinstance(row, dict)]


def _samples(arm: str) -> dict[str, np.ndarray]:
    """EN: read one saved sample file. CN: 读取一个保存的样本文件。"""
    path = OUT / f"samples_{arm.replace('+', '_')}.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    payload = np.load(path)
    return {key: np.asarray(payload[key]) for key in payload.files}


def main() -> int:
    """EN: entry point. CN: 入口。"""
    records = _records()
    target = np.asarray(_samples(ARMS[0])["target"], dtype=np.float64)
    generated = [np.asarray(_samples(arm)["ema"], dtype=np.float64) for arm in ARMS]
    limit = float(
        max(
            1.0,
            np.quantile(np.abs(target), 0.999),
            *(np.quantile(np.abs(points), 0.999) for points in generated),
        )
    )
    limit = float(np.ceil(limit * 10.0) / 10.0)
    fig, axes = plt.subplots(3, 3, figsize=(9.8, 9.8), squeeze=False)
    panels: list[tuple[str, np.ndarray | None]] = [
        ("target p", None),
        *[(arm, points) for arm, points in zip(ARMS, generated, strict=True)],
    ]
    for index, (title, points) in enumerate(panels):
        ax = axes[index // 3, index % 3]
        ax.scatter(
            target[:, 0],
            target[:, 1],
            s=3.0,
            marker="x",
            color=COLOR_TARGET,
            linewidths=0.45,
            alpha=0.32,
        )
        if points is not None:
            ax.scatter(
                points[:, 0],
                points[:, 1],
                s=4.0,
                marker="o",
                color=COLOR_GENERATED,
                edgecolors="none",
                alpha=0.55,
            )
            record = next(r for r in records if str(r.get("arm")) == title)
            metrics = record["metrics"]
            if not isinstance(metrics, dict):
                raise TypeError(f"record {title} has no metrics object")
            ax.set_title(
                f"{title}\nenergy {float(metrics['energy_ema']):.4f}",
                fontsize=7.6,
            )
        else:
            ax.set_title(title, fontsize=8.5)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.set_xticks((-2.0, 0.0, 2.0))
        ax.set_yticks((-2.0, 0.0, 2.0))
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel("$x_1$", fontsize=7)
        if index % 3 == 0:
            ax.set_ylabel("$x_2$", fontsize=7)
    handles = [
        Line2D([], [], linestyle="none", marker="x", color=COLOR_TARGET, label="target p"),
        Line2D([], [], linestyle="none", marker="o", color=COLOR_GENERATED, label="generated q (EMA)"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(
        "Full 8-Gaussians drift/pMF grid",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.95,
        "One seed, 5 000 steps, 128x3 SiLU MLP, batch 256, Adam 1e-3; "
        "pure arms pmf_weight=0, hybrids pmf_weight=1; drift weight 1 everywhere; "
        "MeanFlowDrift is the pure corner loss on MeanFlowMLP.",
        ha="left",
        fontsize=8.0,
        color="#666666",
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.88, bottom=0.07, wspace=0.18, hspace=0.25)
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{FIGURE}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / f"{FIGURE}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "target",
                "arm",
                "energy_ema",
                "energy_raw",
                "energy_floor",
                "sliced_w2_ema",
                "sliced_w2_raw",
                "sliced_w2_floor",
                "pmf_window",
                "drift_window",
                "final_loss",
                "train_seconds",
            ]
        )
        for arm in ARMS:
            record = next(r for r in records if str(r.get("arm")) == arm)
            metrics = record["metrics"]
            if not isinstance(metrics, dict):
                raise TypeError(f"record {arm} has no metrics object")
            writer.writerow(
                [
                    "eight_gaussians",
                    arm,
                    float(metrics["energy_ema"]),
                    float(metrics["energy_raw"]),
                    float(metrics["energy_floor"]),
                    float(metrics["sliced_w2_ema"]),
                    float(metrics["sliced_w2_raw"]),
                    float(metrics["sliced_w2_floor"]),
                    float(metrics["pmf_window"]),
                    float(metrics["drift_window"]),
                    float(metrics["final_loss"]),
                    float(metrics["train_seconds"]),
                ]
            )
    caption_path = OUT / f"{FIGURE}_caption.md"
    caption_path.write_text(
        "\n".join(
            [
                "# Full 8-Gaussians drift/pMF grid",
                "",
                "- Axes: `x_1`, `x_2`; no units.",
                "- Instance: `eight_gaussians` (native 2-D toy).",
                "- Arms: Drift, MeanFlowDrift, IntermediateDrift, IntermediateMultiDrift, pMF,",
                "  pMF+Drift, pMF+IntermediateDrift, pMF+IntermediateMultiDrift.",
                "- Config: 128x3 SiLU MLP, batch 256, 5 000 steps, Adam 1e-3, one seed;",
                "  pure arms pmf_weight=0, hybrids pmf_weight=1; drift weight 1; no warmup/clip.",
                "- Sources: `records.json` and `samples_{arm}.npz` in this directory.",
                "- Conventions: target grey `x`; generated EMA samples orange `o`.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"saved {png}")
    print(f"saved {csv_path}")
    print(f"saved {caption_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
