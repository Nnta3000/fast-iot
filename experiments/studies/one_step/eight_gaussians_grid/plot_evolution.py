"""
EN: **Plot the training evolution of the full 8-Gaussians grid.**

    Reads `evolution.json` and writes a three-panel figure (loss, energy, sliced W2 vs step),
    a long-format CSV and a caption. The loss is logged every 250 steps; the sample metrics
    are evaluated at steps 0, 1 000, 2 500 and 5 000 from EMA snapshots.

CN: **绘制 8-Gaussians 完整网格的训练演化。** 读取 `evolution.json`，写出三联图（loss、energy、
    sliced W2 随步数）、长表 CSV 与说明文件。损失每 250 步记录一次；样本指标在 0、1 000、
    2 500、5 000 步的 EMA 快照上评估。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.eight_gaussians_grid.plot_evolution
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT: Path = Path("experiments/out/one_step/eight_gaussians_grid")
FIGURE: str = "eight_gaussians_grid_evolution"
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


@dataclass(frozen=True)
class LossPoint:
    """One logged loss value."""

    step: float
    loss: float


@dataclass(frozen=True)
class SamplePoint:
    """One snapshot sample metric."""

    step: float
    energy: float
    sliced_w2: float


@dataclass(frozen=True)
class ArmEvolution:
    """Loss and snapshot curves for one arm."""

    loss: tuple[LossPoint, ...]
    sample: tuple[SamplePoint, ...]


def _number(value: object, *, name: str) -> float:
    """EN: validate a JSON number. CN: 校验 JSON 数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def _load() -> tuple[dict[str, ArmEvolution], float, float]:
    """EN: read evolution.json into typed rows. CN: 将 evolution.json 读成有类型的行。"""
    path = OUT / "evolution.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; rerun the grid with snapshots")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain an object")
    arms_raw = payload.get("arms")
    if not isinstance(arms_raw, dict):
        raise TypeError(f"{path} has no arms object")
    arms: dict[str, ArmEvolution] = {}
    first_arm_data: dict[str, object] | None = None
    for arm, data in arms_raw.items():
        if not isinstance(arm, str) or not isinstance(data, dict):
            raise TypeError(f"{path} has a malformed arm entry {arm!r}")
        if first_arm_data is None:
            first_arm_data = dict(data)
        loss_raw = data.get("loss")
        sample_raw = data.get("sample")
        if not isinstance(loss_raw, list) or not isinstance(sample_raw, list):
            raise TypeError(f"{path} arm {arm!r} lacks loss/sample lists")
        loss_points: list[LossPoint] = []
        for row in loss_raw:
            if not isinstance(row, dict):
                raise TypeError(f"{path} arm {arm!r} has a malformed loss row")
            loss_points.append(
                LossPoint(
                    step=_number(row.get("step"), name=f"{arm}.loss.step"),
                    loss=_number(row.get("loss"), name=f"{arm}.loss.loss"),
                )
            )
        sample_points: list[SamplePoint] = []
        for row in sample_raw:
            if not isinstance(row, dict):
                raise TypeError(f"{path} arm {arm!r} has a malformed sample row")
            sample_points.append(
                SamplePoint(
                    step=_number(row.get("step"), name=f"{arm}.sample.step"),
                    energy=_number(
                        row.get("energy_ema"), name=f"{arm}.sample.energy"
                    ),
                    sliced_w2=_number(
                        row.get("sliced_w2_ema"), name=f"{arm}.sample.sliced_w2"
                    ),
                )
            )
        arms[arm] = ArmEvolution(tuple(loss_points), tuple(sample_points))
    floor_source = payload.get("energy_floor")
    if floor_source is None and first_arm_data is not None:
        floor_source = first_arm_data.get("energy_floor")
    w2_floor_source = payload.get("sliced_w2_floor")
    if w2_floor_source is None and first_arm_data is not None:
        w2_floor_source = first_arm_data.get("sliced_w2_floor")
    energy_floor = _number(floor_source, name="energy_floor")
    w2_floor = _number(w2_floor_source, name="sliced_w2_floor")
    return arms, energy_floor, w2_floor


def main() -> int:
    """EN: entry point. CN: 入口。"""
    arms, energy_floor, w2_floor = _load()
    colors = plt.cm.tab10(np.linspace(0.0, 0.9, len(ARMS)))
    markers = ("o", "s", "^", "v", "D", "P", "X", "*")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    for index, arm in enumerate(ARMS):
        data = arms.get(arm)
        if data is None:
            continue
        loss_steps = [point.step for point in data.loss]
        loss_values = [point.loss for point in data.loss]
        sample_steps = [point.step for point in data.sample]
        energy_values = [point.energy for point in data.sample]
        w2_values = [point.sliced_w2 for point in data.sample]
        style = {
            "color": colors[index],
            "marker": markers[index],
            "markersize": 3.5,
            "linewidth": 1.2,
            "label": arm,
        }
        axes[0].plot(loss_steps, loss_values, **style)
        axes[1].plot(sample_steps, energy_values, **style)
        axes[2].plot(sample_steps, w2_values, **style)

    axes[0].set_title("Total loss", fontsize=10)
    axes[0].set_ylabel("loss (log scale)")
    axes[1].set_title("Energy distance (EMA)", fontsize=10)
    axes[1].set_ylabel("energy distance (log scale)")
    axes[2].set_title("Sliced W2 (EMA)", fontsize=10)
    axes[2].set_ylabel("sliced W2 (log scale)")
    for ax in axes:
        ax.set_xlabel("training step")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.2, linewidth=0.5)
    axes[1].axhline(
        energy_floor,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="target-to-target floor",
    )
    axes[2].axhline(
        w2_floor,
        color="black",
        linestyle="--",
        linewidth=1.0,
        label="target-to-target floor",
    )
    axes[1].legend(fontsize=7, loc="best")
    axes[2].legend(fontsize=7, loc="best")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(
        "8-Gaussians grid evolution",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.94,
        "One seed, 5 000 steps, 128x3 SiLU MLP, batch 256, Adam 1e-3; "
        "loss logged every 250 steps; sample metrics at EMA snapshots 0/1000/2500/5000.",
        ha="left",
        fontsize=8.0,
        color="#666666",
    )
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.27, wspace=0.28)
    png = OUT / f"{FIGURE}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / f"{FIGURE}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "metric", "step", "value"])
        for arm in ARMS:
            data = arms.get(arm)
            if data is None:
                continue
            for point in data.loss:
                writer.writerow([arm, "loss", point.step, point.loss])
            for point in data.sample:
                writer.writerow([arm, "energy", point.step, point.energy])
                writer.writerow([arm, "sliced_w2", point.step, point.sliced_w2])
        for step in (0.0, 1_000.0, 2_500.0, 5_000.0):
            writer.writerow(["floor", "energy", step, energy_floor])
            writer.writerow(["floor", "sliced_w2", step, w2_floor])

    caption_path = OUT / f"{FIGURE}_caption.md"
    caption_path.write_text(
        "\n".join(
            [
                "# 8-Gaussians grid evolution",
                "",
                "- X axis: training step (0-5 000).",
                "- Y axes: total loss, energy distance, sliced W2; all log scale.",
                "- Instance: `eight_gaussians`; arms: Drift, MeanFlowDrift, IntermediateDrift,",
                "  IntermediateMultiDrift, pMF, pMF+Drift, pMF+IntermediateDrift,",
                "  pMF+IntermediateMultiDrift.",
                "- Config: one seed, 128x3 SiLU MLP, batch 256, Adam 1e-3; loss logged every",
                "  250 steps; sample metrics from EMA snapshots at 0/1000/2500/5000 steps.",
                "- Dashed black lines: target-to-target floors for the sample metrics.",
                "- Sources: `evolution.json` and `snapshots_{arm}.npz` in this directory.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"saved {png}")
    print(f"saved {csv_path}")
    print(f"saved {caption_path}")
    print(
        "Caption: 8-Gaussians grid evolution; loss every 250 steps, sample metrics at "
        f"EMA snapshots 0/1000/2500/5000; floors energy={energy_floor:.5f}, "
        f"sliced_w2={w2_floor:.5f}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
