"""
EN: **Visual and tabular comparison for the 5k Swiss-roll pMF check.**

    Reads `records_<tag>.json` and `snapshots_<tag>_D*.npz`, projects every sample back to the
    original 2-D coordinates with the saved orthonormal matrix `P`, and writes a 3 x D panel
    (ground truth, x-pred, u-pred) plus a CSV.

CN: **5k Swiss-roll pMF 检查的图表对比。** 读取 `records_<tag>.json` 与
    `snapshots_<tag>_D*.npz`，用保存的正交矩阵 `P` 把样本投影回原始二维坐标，写出
    “真实 / x-pred / u-pred” 的 3×D 面板与 CSV。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll_5k.analyse --tag lr3e-4
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUT: Path = Path("experiments/out/one_step/mean_flow_swiss_roll_5k")
DIMS: tuple[int, ...] = (2, 8, 16, 512)
COLOR_TARGET = "#606080"
COLOR_GENERATED = "#ff8020"


def _records(tag: str) -> list[dict[str, object]]:
    """EN: read one run's records. CN: 读取一次运行的记录。"""
    path = OUT / f"records_{tag}.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not isinstance(rows, list):
        raise TypeError(f"{path} has a non-list 'records' field")
    return [dict(row) for row in rows if isinstance(row, dict)]


def _record(
    records: list[dict[str, object]], dim: int, prediction: str
) -> dict[str, object] | None:
    """EN: find one `(dim, prediction)` record. CN: 找一个 `(dim, 预测)` 记录。"""
    for record in records:
        if (
            str(record.get("geometry")) == f"swiss_roll_D{dim}"
            and str(record.get("arm")) == f"mean_flow_{prediction}"
        ):
            return record
    return None


def _snapshot(tag: str, dim: int) -> dict[str, np.ndarray]:
    """EN: read one dimension's samples and projection. CN: 读取一个维度的样本与投影。"""
    path = OUT / f"snapshots_{tag}_D{dim}.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    payload = np.load(path)
    return {key: np.asarray(payload[key]) for key in payload.files}


def _metrics(record: dict[str, object]) -> dict[str, float]:
    """EN: extract numeric metrics. CN: 提取数值指标。"""
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        raise TypeError("record has no metrics object")
    return {str(key): float(value) for key, value in metrics.items()}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """EN: parse the tag and optional dimension override. CN: 解析 tag 与可选维度。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", type=str, default="main")
    parser.add_argument("--dims", type=int, nargs="+", default=list(DIMS))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    args = _parse_args(argv)
    records = _records(args.tag)
    present_dims = tuple(
        dim for dim in args.dims if (OUT / f"snapshots_{args.tag}_D{dim}.npz").is_file()
    )
    if not present_dims:
        raise SystemExit(f"no snapshots for tag {args.tag!r}")
    fig, axes = plt.subplots(
        3,
        len(present_dims),
        figsize=(3.2 * len(present_dims), 9.4),
        squeeze=False,
    )
    csv_rows: list[list[object]] = []
    limit = 0.0
    snapshots: dict[int, dict[str, np.ndarray]] = {}
    for dim in present_dims:
        payload = _snapshot(args.tag, dim)
        snapshots[dim] = payload
        target_2d = np.asarray(payload["target_2d"], dtype=np.float64)
        limit = max(limit, float(np.quantile(np.abs(target_2d), 0.999)))
    limit = float(np.ceil((limit + 0.2) * 10.0) / 10.0)

    for column, dim in enumerate(present_dims):
        payload = snapshots[dim]
        projection = np.asarray(payload["projection"], dtype=np.float64)
        target_2d = np.asarray(payload["target_2d"], dtype=np.float64)
        panels: list[tuple[str, np.ndarray | None]] = [("ground truth", target_2d)]
        for prediction in ("x", "u"):
            key = f"{prediction}_ema"
            if key not in payload:
                panels.append((f"{prediction}-pred (missing)", None))
                continue
            projected = np.asarray(payload[key], dtype=np.float64) @ projection
            record = _record(records, dim, prediction)
            if record is None:
                title = f"{prediction}-pred"
            else:
                metrics = _metrics(record)
                title = (
                    f"{prediction}-pred  energy {metrics['energy_ema']:.3f}  "
                    f"curve {metrics['curve_nn_median_ema']:.2f}"
                )
            panels.append((title, projected))
        for row, (title, points) in enumerate(panels):
            ax = axes[row, column]
            if row == 0:
                ax.scatter(
                    target_2d[:, 0],
                    target_2d[:, 1],
                    s=2.0,
                    marker="x",
                    color=COLOR_TARGET,
                    linewidths=0.35,
                    alpha=0.35,
                )
            elif points is not None:
                ax.scatter(
                    target_2d[:, 0],
                    target_2d[:, 1],
                    s=1.5,
                    marker="x",
                    color=COLOR_TARGET,
                    linewidths=0.3,
                    alpha=0.18,
                )
                ax.scatter(
                    points[:, 0],
                    points[:, 1],
                    s=2.5,
                    marker="o",
                    color=COLOR_GENERATED,
                    edgecolors="none",
                    alpha=0.55,
                )
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6.5)
            ax.set_title(title, fontsize=7.5)
            if row == 0:
                ax.set_ylabel(f"D={dim}\nPC$_2$", fontsize=8)
            if row == 2:
                ax.set_xlabel("PC$_1$")
        for prediction in ("x", "u"):
            record = _record(records, dim, prediction)
            if record is None:
                continue
            metrics = _metrics(record)
            csv_rows.append(
                [
                    dim,
                    prediction,
                    metrics["energy_ema"],
                    metrics["energy_floor"],
                    metrics["sliced_w2_ema"],
                    metrics["residual_ema"],
                    metrics["curve_nn_median_ema"],
                    metrics["curve_nn_median_floor"],
                    metrics["final_loss"],
                    metrics["windowed_loss"],
                ]
            )

    fig.suptitle(
        "5k pMF on projected noisy Swiss rolls",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.955,
        "7x256 ReLU MLP; 5k steps, batch 512, one seed; 2-D noise 0.15 before projection; "
        "1-NFE EMA samples; coordinates from the known projection P.",
        ha="left",
        fontsize=8.0,
        color="#666666",
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.90, bottom=0.06, wspace=0.08, hspace=0.18)
    png = OUT / f"mean_flow_swiss_roll_5k_{args.tag}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    csv_path = OUT / f"mean_flow_swiss_roll_5k_{args.tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dim",
                "prediction",
                "energy_ema",
                "energy_floor",
                "sliced_w2_ema",
                "residual_ema",
                "curve_nn_median_ema",
                "curve_nn_median_floor",
                "final_loss",
                "windowed_loss",
            ]
        )
        writer.writerows(csv_rows)
    print(f"saved {png}")
    print(f"saved {csv_path}")
    for row in csv_rows:
        print(
            f"D={row[0]} {row[1]}: energy {row[2]:.5f} (floor {row[3]:.5f}), "
            f"residual {row[5]:.3e}, curve {row[6]:.4f} (floor {row[7]:.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
