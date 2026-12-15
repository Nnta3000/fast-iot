"""
EN: **Visual and tabular report for the two-time drifting toy study.**

    Reads the study's saved records and samples and writes a target-vs-generated panel plus a
    CSV. This is a study-local diagnostic, not a formal paper figure.

CN: **两时间 drifting toy 研究的图表报告。** 读取已保存记录与样本，写出目标/生成对照图与 CSV。
    这是研究内诊断，不是正式论文图。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.two_time_drift_toys.analyse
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

OUT: Path = Path("experiments/out/one_step/two_time_drift_toys")
FIGURE: str = "two_time_drift_toys"
TARGETS: tuple[str, ...] = ("two_moons", "checkerboard4")
ARMS: tuple[str, ...] = ("pmf", "corner", "IntermediateDrift", "IntermediateMultiDrift")
ARM_ALIASES: dict[str, str] = {"IntermediateDrift": "r0", "IntermediateMultiDrift": "all"}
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


def _arm_record(
    records: list[dict[str, object]], target: str, arm: str
) -> dict[str, object]:
    """EN: find one (target, arm) record, accepting the old arm aliases.
    CN: 找一个 (目标, 臂) 记录，并接受旧臂名。"""
    names = (arm, ARM_ALIASES.get(arm))
    for name in names:
        if name is None:
            continue
        for record in records:
            if str(record.get("geometry")) == target and str(record.get("arm")) == name:
                return record
    raise KeyError(f"missing record for {target}/{arm}")


def _samples(target: str, arm: str) -> dict[str, np.ndarray]:
    """EN: read one saved sample file, accepting the old arm aliases.
    CN: 读取一个保存的样本文件，并接受旧臂名。"""
    names = (arm, ARM_ALIASES.get(arm))
    for name in names:
        if name is None:
            continue
        path = OUT / f"samples_{target}_{name}.npz"
        if path.is_file():
            payload = np.load(path)
            return {key: np.asarray(payload[key]) for key in payload.files}
    raise SystemExit(f"missing sample file for {target}/{arm}")


def main() -> int:
    """EN: entry point. CN: 入口。"""
    records = _records()
    fig, axes = plt.subplots(
        len(TARGETS),
        len(ARMS) + 1,
        figsize=(3.0 * (len(ARMS) + 1), 3.2 * len(TARGETS)),
        squeeze=False,
    )
    csv_rows: list[list[object]] = []
    for row, target in enumerate(TARGETS):
        base = _samples(target, "pmf")
        target_points = np.asarray(base["target"], dtype=np.float64)
        generated_arrays = [
            np.asarray(_samples(target, arm)["ema"], dtype=np.float64) for arm in ARMS
        ]
        limit = float(
            max(
                1.0,
                np.quantile(np.abs(target_points), 0.999),
                *(np.quantile(np.abs(points), 0.999) for points in generated_arrays),
            )
        )
        limit = float(np.ceil(limit * 10.0) / 10.0)
        panels: list[tuple[str, np.ndarray | None]] = [
            ("target p", None),
            *[(arm, points) for arm, points in zip(ARMS, generated_arrays, strict=True)],
        ]
        for column, (title, points) in enumerate(panels):
            ax = axes[row, column]
            ax.scatter(
                target_points[:, 0],
                target_points[:, 1],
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
                record = _arm_record(records, target, title)
                metrics = record["metrics"]
                if not isinstance(metrics, dict):
                    raise TypeError(f"record {target}/{title} has no metrics object")
                ax.set_title(
                    f"{title}  energy {float(metrics['energy_ema']):.4f}",
                    fontsize=8.0,
                )
            else:
                ax.set_title(title, fontsize=8.5)
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect("equal")
            ax.set_xticks((-2.0, 0.0, 2.0))
            ax.set_yticks((-2.0, 0.0, 2.0))
            ax.tick_params(labelsize=7)
            if row == len(TARGETS) - 1:
                ax.set_xlabel("$x_1$")
            if column == 0:
                ax.set_ylabel(f"{target}\n$x_2$", fontsize=8)
        for arm in ARMS:
            record = _arm_record(records, target, arm)
            metrics = record["metrics"]
            if not isinstance(metrics, dict):
                raise TypeError(f"record {target}/{arm} has no metrics object")
            csv_rows.append(
                [
                    target,
                    arm,
                    float(metrics["energy_ema"]),
                    float(metrics["energy_raw"]),
                    float(metrics["energy_floor"]),
                    float(metrics["sliced_w2_ema"]),
                    float(metrics["sliced_w2_raw"]),
                    float(metrics["sliced_w2_floor"]),
                    float(metrics["pmf_window"]),
                    float(metrics["drift_window"]),
                    float(metrics["drift_norm_window"]),
                    float(metrics["final_loss"]),
                ]
            )

    handles = [
        Line2D([], [], linestyle="none", marker="x", color=COLOR_TARGET, label="target p"),
        Line2D([], [], linestyle="none", marker="o", color=COLOR_GENERATED, label="generated q (EMA)"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(
        "Two-time drift on native 2-D toys",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.95,
        "One seed, 5 000 steps, 128x3 SiLU MLP; pMF batch 256; drift batch 256 "
        "(2 groups of 128), lambda=10; target grey, EMA samples orange.",
        ha="left",
        fontsize=8.0,
        color="#666666",
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.06, wspace=0.08, hspace=0.20)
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
                "drift_norm_window",
                "final_loss",
            ]
        )
        writer.writerows(csv_rows)
    caption_path = OUT / f"{FIGURE}_caption.md"
    caption_path.write_text(
        "\n".join(
            [
                "# Two-time drift on native 2-D toys",
                "",
                "- Axes: `x_1`, `x_2`; no units.",
                "- Instances: `two_moons`, `checkerboard4` (native 2-D toys).",
                "- Methods: pMF x-prediction alone; pMF plus drift at `(0,1)` (`corner`);",
                "  pMF plus IntermediateDrift (`r=0` for all `t`); pMF plus IntermediateMultiDrift",
                "  (all `r<=t`).",
                "- Config: 128x3 SiLU MLP; 5 000 steps; Adam `1e-4`; batch 256; one seed;",
                "  drift batch 256 (2 groups of 128), 128 positives, `lambda=10`, field",
                "  temperatures `(0.1, 0.5)`, min gap `0.05`, warmup 500.",
                "- Sources: `records.json` and `samples_{target}_{arm}.npz` in this directory.",
                "- Conventions: target is grey `x`; generated EMA samples are orange `o`.",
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
