"""
EN: **Visual diagnostic for the MeanFlow basic check.**

    Reads `records.json` and the per-target snapshot files, then writes a target-vs-generated
    panel and a small CSV under the study's run directory. This is a study-local diagnostic,
    not a formal paper figure and not an F-number.

CN: **MeanFlow 基础检查的可视化诊断。** 读取 `records.json` 与各目标的快照文件，在研究输出目录
    写目标/生成对照图与一个小 CSV。它是研究内诊断，不是正式论文图，也不是 F 编号图。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_toys.analyse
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

OUT: Path = Path("experiments/out/one_step/mean_flow_toys")
FIGURE: str = "mean_flow_final"
SNAPSHOT_STEPS: tuple[int, ...] = (1000, 5000)
COLOR_TARGET = "#606080"
COLOR_GENERATED = "#ff8020"


def _records() -> list[dict]:
    """EN: read the study records. CN: 读取研究记录。"""
    path = OUT / "records.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the study first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not rows:
        raise SystemExit(f"{path} has no records")
    return [dict(row) for row in rows]


def _snapshot(target: str) -> dict[str, np.ndarray]:
    """EN: read one target's snapshots. CN: 读取一个目标的快照。"""
    path = OUT / f"snapshots_{target}.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    payload = np.load(path)
    return {key: np.asarray(payload[key]) for key in payload.files}


def _step_index(steps: np.ndarray, wanted: int) -> int:
    """EN: index of a requested snapshot step. CN: 请求快照步的索引。"""
    matches = np.where(steps == wanted)[0]
    if matches.size != 1:
        raise SystemExit(f"snapshot step {wanted} is not present exactly once in {steps.tolist()}")
    return int(matches[0])


def main() -> int:
    """EN: entry point. CN: 入口。"""
    records = _records()
    fig, axes = plt.subplots(
        len(records),
        len(SNAPSHOT_STEPS) + 1,
        figsize=(3.0 * (len(SNAPSHOT_STEPS) + 1), 3.0 * len(records)),
        squeeze=False,
    )
    csv_rows: list[list[object]] = []
    for row, record in enumerate(records):
        target_name = str(record["geometry"])
        payload = _snapshot(target_name)
        target = np.asarray(payload["target"], dtype=np.float64)
        steps = np.asarray(payload["steps"], dtype=np.int64)
        samples = np.asarray(payload["samples"], dtype=np.float64)
        metrics = record["metrics"]
        limit = float(
            max(
                1.0,
                np.quantile(np.abs(target), 0.999),
                np.quantile(np.abs(samples), 0.999),
            )
        )
        limit = float(np.ceil(limit * 10.0) / 10.0)
        panels = [("target p", None), *[(f"step {int(step)}", step) for step in SNAPSHOT_STEPS]]
        for column, (title, step) in enumerate(panels):
            ax = axes[row, column]
            ax.scatter(
                target[:, 0],
                target[:, 1],
                s=3.0,
                marker="x",
                color=COLOR_TARGET,
                linewidths=0.45,
                alpha=0.32,
            )
            if step is not None:
                index = _step_index(steps, int(step))
                generated = samples[index]
                ax.scatter(
                    generated[:, 0],
                    generated[:, 1],
                    s=4.0,
                    marker="o",
                    color=COLOR_GENERATED,
                    edgecolors="none",
                    alpha=0.55,
                )
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect("equal")
            ax.set_xticks((-2.0, 0.0, 2.0))
            ax.set_yticks((-2.0, 0.0, 2.0))
            ax.tick_params(labelsize=7)
            ax.set_title(title, fontsize=8.5)
            if row == len(records) - 1:
                ax.set_xlabel("$x_1$")
            if column == 0:
                ax.set_ylabel("$x_2$", fontsize=8)
            if step is not None and step == SNAPSHOT_STEPS[-1]:
                ax.set_title(
                    f"step {int(step)}   energy {float(metrics['energy_distance']):.4f}",
                    fontsize=8.0,
                )
        csv_rows.append(
            [
                target_name,
                float(metrics["energy_distance"]),
                float(metrics["energy_floor"]),
                float(metrics["sliced_w2"]),
                float(metrics["sliced_w2_floor"]),
                float(metrics["final_loss"]),
            ]
        )

    handles = [
        Line2D([], [], linestyle="none", marker="x", color=COLOR_TARGET, label="target p"),
        Line2D([], [], linestyle="none", marker="o", color=COLOR_GENERATED, label="generated q"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(
        "MeanFlow on native 2-D toys",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.945,
        "One seed, 5 000 steps, x-prediction; target in grey, generated in orange. "
        "Not the paper's projected Swiss-roll toy.",
        ha="left",
        fontsize=8.5,
        color="#666666",
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.08, wspace=0.08, hspace=0.18)
    for row, record in enumerate(records):
        bbox = axes[row, 0].get_position()
        fig.text(
            0.015,
            0.5 * (bbox.y0 + bbox.y1),
            str(record["geometry"]),
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.5,
            color="#333333",
        )
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{FIGURE}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / f"{FIGURE}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["target", "energy_distance", "energy_floor", "sliced_w2", "sliced_w2_floor", "final_loss"]
        )
        writer.writerows(csv_rows)
    print(f"saved {png}")
    print(f"saved {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
