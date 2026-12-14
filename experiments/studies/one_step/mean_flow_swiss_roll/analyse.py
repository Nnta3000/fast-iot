"""
EN: **Visual and tabular diagnostic for the projected Swiss-roll MeanFlow check.**

    Reads `records.json` and `snapshots_D*.npz`, projects each target and its generated samples
    into the target's first two PCA coordinates, and writes a study-local panel plus a CSV.
    This is not a formal paper figure.

CN: **投影 Swiss-roll MeanFlow 检查的图表诊断。** 读取 `records.json` 与 `snapshots_D*.npz`，
    把目标与生成样本投影到目标的前两个 PCA 坐标，写研究内对照图与 CSV。这不是正式论文图。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.analyse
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
from scipy.spatial import KDTree

OUT: Path = Path("experiments/out/one_step/mean_flow_swiss_roll")
FIGURE: str = "mean_flow_swiss_roll"
COLOR_TARGET = "#606080"
COLOR_GENERATED = "#ff8020"
DIMS: tuple[int, ...] = (2, 16, 512)


def _records() -> list[dict]:
    """EN: read study records. CN: 读取研究记录。"""
    path = OUT / "records.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the study first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not rows:
        raise SystemExit(f"{path} has no records")
    return [dict(row) for row in rows]


def _snapshot(dim: int) -> dict[str, np.ndarray]:
    """EN: read one ambient-dimension snapshot. CN: 读取一个环境维度的快照。"""
    path = OUT / f"snapshots_D{dim}.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    payload = np.load(path)
    return {key: np.asarray(payload[key]) for key in payload.files}


def _pca_basis(target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """EN: target mean and first two PCA directions. CN: 目标均值与前两个 PCA 方向。"""
    mean = target.mean(axis=0)
    _, _, vh = np.linalg.svd(target - mean, full_matrices=False)
    return mean, vh[:2].T


def _curve_stats(points: np.ndarray, tree: KDTree) -> tuple[float, float]:
    """EN: median and mean distance from points to the target curve in PCA coordinates.
    CN: 在 PCA 坐标中，点到目标曲线的距离中位数与均值。
    """
    distances, _ = tree.query(points)
    return float(np.median(distances)), float(np.mean(distances))


def _arm(records: list[dict], dim: int, prediction: str) -> dict:
    """EN: find the record for one (D, prediction) arm. CN: 找一个 (D, 预测) 臂的记录。"""
    for record in records:
        if str(record["geometry"]) == f"swiss_roll_D{dim}" and str(record["arm"]) == f"mean_flow_{prediction}":
            return record
    raise SystemExit(f"missing record for D={dim}, prediction={prediction}")


def main() -> int:
    """EN: entry point. CN: 入口。"""
    records = _records()
    fig, axes = plt.subplots(
        len(DIMS),
        3,
        figsize=(9.0, 2.9 * len(DIMS)),
        squeeze=False,
    )
    csv_rows: list[list[object]] = []
    for row, dim in enumerate(DIMS):
        payload = _snapshot(dim)
        target = np.asarray(payload["target"], dtype=np.float64)
        mean, basis = _pca_basis(target)
        projected_target = (target - mean) @ basis
        curve_tree = KDTree(projected_target)
        floor_nn = curve_tree.query(projected_target, k=2)[0][:, 1]
        floor_median = float(np.median(floor_nn))
        limit = float(
            max(
                1.0,
                np.quantile(np.abs(projected_target), 0.999),
                np.quantile(np.abs((np.asarray(payload["x_ema"], dtype=np.float64) - mean) @ basis), 0.999),
                np.quantile(np.abs((np.asarray(payload["u_ema"], dtype=np.float64) - mean) @ basis), 0.999),
            )
        )
        limit = float(np.ceil(limit * 10.0) / 10.0)
        panels = (
            ("target p", projected_target, COLOR_TARGET, "x"),
            ("x-pred", (np.asarray(payload["x_ema"], dtype=np.float64) - mean) @ basis, COLOR_GENERATED, "o"),
            ("u-pred", (np.asarray(payload["u_ema"], dtype=np.float64) - mean) @ basis, COLOR_GENERATED, "o"),
        )
        for column, (title, points, color, marker) in enumerate(panels):
            ax = axes[row, column]
            ax.scatter(
                projected_target[:, 0],
                projected_target[:, 1],
                s=2.0,
                marker="x",
                color=COLOR_TARGET,
                linewidths=0.35,
                alpha=0.3,
            )
            if column > 0:
                ax.scatter(
                    points[:, 0],
                    points[:, 1],
                    s=2.5,
                    marker="o",
                    color=color,
                    edgecolors="none",
                    alpha=0.5,
                )
                prediction = "x" if column == 1 else "u"
                record = _arm(records, dim, prediction)
                metrics = record["metrics"]
                ax.set_title(
                    f"{title}  energy {float(metrics['energy_ema']):.3f}  "
                    f"res {float(metrics['residual_ema']):.2e}",
                    fontsize=7.8,
                )
            else:
                ax.set_title(title, fontsize=8.5)
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6.5)
            if column == 0:
                ax.set_ylabel(f"D={dim}\nPC$_2$", fontsize=8)
            if row == len(DIMS) - 1:
                ax.set_xlabel("PC$_1$")

        for prediction in ("x", "u"):
            record = _arm(records, dim, prediction)
            metrics = record["metrics"]
            ema_points = (np.asarray(payload[f"{prediction}_ema"], dtype=np.float64) - mean) @ basis
            raw_points = (np.asarray(payload[f"{prediction}_raw"], dtype=np.float64) - mean) @ basis
            ema_median, ema_mean = _curve_stats(ema_points, curve_tree)
            raw_median, raw_mean = _curve_stats(raw_points, curve_tree)
            print(
                f"D={dim} {prediction}: curve NN median EMA {ema_median:.4f}, "
                f"raw {raw_median:.4f}, target floor {floor_median:.4f}"
            )
            csv_rows.append(
                [
                    dim,
                    prediction,
                    float(metrics["energy_ema"]),
                    float(metrics["energy_raw"]),
                    float(metrics["energy_floor"]),
                    float(metrics["sliced_w2_ema"]),
                    float(metrics["sliced_w2_raw"]),
                    float(metrics["sliced_w2_floor"]),
                    float(metrics["residual_ema"]),
                    float(metrics["residual_raw"]),
                    float(metrics["residual_floor"]),
                    float(metrics["final_loss"]),
                    ema_median,
                    ema_mean,
                    raw_median,
                    raw_mean,
                    floor_median,
                ]
            )

    handles = [
        Line2D([], [], linestyle="none", marker="x", color=COLOR_TARGET, label="target p"),
        Line2D([], [], linestyle="none", marker="o", color=COLOR_GENERATED, label="generated q (EMA)"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(
        "MeanFlow on projected Swiss rolls",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.95,
        "7-layer 256-wide ReLU MLP; one seed, 5 000 steps; target grey, EMA samples orange; "
        "panels use the target's first two PCA coordinates.",
        ha="left",
        fontsize=8.0,
        color="#666666",
    )
    fig.subplots_adjust(left=0.07, right=0.985, top=0.88, bottom=0.06, wspace=0.08, hspace=0.22)
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{FIGURE}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / f"{FIGURE}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dim",
                "prediction",
                "energy_ema",
                "energy_raw",
                "energy_floor",
                "sliced_w2_ema",
                "sliced_w2_raw",
                "sliced_w2_floor",
                "residual_ema",
                "residual_raw",
                "residual_floor",
                "final_loss",
                "curve_nn_median_ema",
                "curve_nn_mean_ema",
                "curve_nn_median_raw",
                "curve_nn_mean_raw",
                "curve_nn_median_floor",
            ]
        )
        writer.writerows(csv_rows)
    print(f"saved {png}")
    print(f"saved {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
