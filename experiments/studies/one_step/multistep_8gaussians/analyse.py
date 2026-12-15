"""
EN: **Visual report for the multi-step IntermediateMultiDrift study on 8-Gaussians.**

    Reads `records.json` and `multistep_samples.npz` and writes an endpoint panel, CSV and
    caption. This is a study-local diagnostic, not a formal paper figure.

CN: **8-Gaussians 上 IntermediateMultiDrift 多步研究的可视化报告。** 读取 `records.json` 与
    `multistep_samples.npz`，写出端点对照图、CSV 与说明文件。这是研究内诊断，不是正式论文图。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.multistep_8gaussians.analyse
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

OUT: Path = Path("experiments/out/one_step/multistep_8gaussians")
FIGURE: str = "multistep_8gaussians"
K_VALUES: tuple[int, ...] = (1, 2, 4, 8, 16)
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


def main() -> int:
    """EN: entry point. CN: 入口。"""
    records = _records()
    payload = np.load(OUT / "multistep_samples.npz")
    target = np.asarray(payload["target"], dtype=np.float64)
    points = {
        k: np.asarray(payload[f"K{k}"], dtype=np.float64) for k in K_VALUES
    }
    limit = float(
        max(
            1.0,
            np.quantile(np.abs(target), 0.999),
            *(np.quantile(np.abs(p), 0.999) for p in points.values()),
        )
    )
    limit = float(np.ceil(limit * 10.0) / 10.0)
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.6), squeeze=False)
    panels: list[tuple[str, np.ndarray | None]] = [
        ("target p", None),
        *[(f"K={k}", points[k]) for k in K_VALUES],
    ]
    for index, (title, current) in enumerate(panels):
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
        if current is not None:
            ax.scatter(
                current[:, 0],
                current[:, 1],
                s=4.0,
                marker="o",
                color=COLOR_GENERATED,
                edgecolors="none",
                alpha=0.55,
            )
            record = next(r for r in records if str(r.get("arm")) == f"K{title.split('=')[1]}")
            metrics = record["metrics"]
            if not isinstance(metrics, dict):
                raise TypeError(f"record {title} has no metrics object")
            ax.set_title(
                f"{title}  energy {float(metrics['energy_ema']):.4f}",
                fontsize=8.5,
            )
        else:
            ax.set_title(title, fontsize=8.5)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        ax.set_xticks((-2.0, 0.0, 2.0))
        ax.set_yticks((-2.0, 0.0, 2.0))
        ax.tick_params(labelsize=7)
        ax.set_xlabel("$x_1$")
        if index % 3 == 0:
            ax.set_ylabel("$x_2$", fontsize=8)
    handles = [
        Line2D([], [], linestyle="none", marker="x", color=COLOR_TARGET, label="target p"),
        Line2D([], [], linestyle="none", marker="o", color=COLOR_GENERATED, label="generated q (EMA)"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(
        "Multi-step IntermediateMultiDrift on 8-Gaussians",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.94,
        "One seed, 5 000 steps, 128x3 SiLU MLP, pure IntermediateMultiDrift; EMA model composed "
        "on decreasing grids.",
        ha="left",
        fontsize=8.0,
        color="#666666",
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.87, bottom=0.08, wspace=0.12, hspace=0.28)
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
                "energy",
                "energy_floor",
                "sliced_w2",
                "sliced_w2_floor",
            ]
        )
        for k in K_VALUES:
            record = next(r for r in records if str(r.get("arm")) == f"K{k}")
            metrics = record["metrics"]
            if not isinstance(metrics, dict):
                raise TypeError(f"record K{k} has no metrics object")
            writer.writerow(
                [
                    "eight_gaussians",
                    f"K{k}",
                    float(metrics["energy_ema"]),
                    float(metrics["energy_floor"]),
                    float(metrics["sliced_w2_ema"]),
                    float(metrics["sliced_w2_floor"]),
                ]
            )
    caption_path = OUT / f"{FIGURE}_caption.md"
    caption_path.write_text(
        "\n".join(
            [
                "# Multi-step IntermediateMultiDrift on 8-Gaussians",
                "",
                "- Axes: `x_1`, `x_2`; no units.",
                "- Instance: `eight_gaussians` (native 2-D toy).",
                "- Method: pure IntermediateMultiDrift (no pMF), trained 5 000 steps, one seed;",
                "  the same EMA model is composed on decreasing grids of K = 1, 2, 4, 8, 16 steps.",
                "- Config: 128x3 SiLU MLP, batch 256, Adam 1e-3; field Laplacian temps (0.1, 0.5).",
                "- Sources: `records.json`, `multistep_samples.npz` in this directory.",
                "- Conventions: target grey `x`; generated EMA endpoints orange `o`.",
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
