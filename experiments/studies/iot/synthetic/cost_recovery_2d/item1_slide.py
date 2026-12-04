"""
EN: **Item 1 slide figure — E1/E2 cost error against the Sinkhorn temperature.**

    Two panels (Family A, Family B), shared y axis, one shared legend. Rebuilt from `ITEM1_PER_INSTANCE.csv` only;
    nothing is retrained. Blue circles: E1 = exact regret evaluated on the Sinkhorn observation. Orange squares:
    E2 = entropic regret at the true epsilon. Grey dashed: E1 on the exact observation (the no-noise reference).

    Deviations from the report figure are deliberate and only cosmetic: larger type for projection, a single shared
    legend, fixed y range 0-0.55, and an annotation of the epsilon = 0.01 values.

    Run:
        python -m experiments.studies.iot.synthetic.cost_recovery_2d.item1_slide

CN: **Item 1 幻灯图**：E1/E2 成本误差随 Sinkhorn ε 的变化。只读 `ITEM1_PER_INSTANCE.csv`，不重训。
    与报告图的差别仅在外观：投影字号、共享图例、固定 y 范围、ε=0.01 标注。
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "ITEM1_PER_INSTANCE.csv"
EPS = (0.01, 0.1, 1.0, 10.0)
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#666666"


def _mean_sem(values: list[float]) -> tuple[float, float]:
    """EN: mean and SEM. CN: 均值与标准误。"""
    mean = float(np.mean(values))
    sem = float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, sem


def _cell(rows: list[dict[str, str]], family: str, estimator: str, observation: str,
          eps: float | None = None) -> tuple[int, float, float]:
    """EN: one cell's (n, mean, sem) of the double-centred cost error. CN: 一个 cell 的 (n, 均值, 标准误)。"""
    subset = [row for row in rows if row["family"] == family and row["estimator"] == estimator
              and row["observation"] == observation]
    subset = [row for row in subset if abs(float(row["eps"]) - eps) < 1e-12] if eps is not None else subset
    values = [float(row["cost_rel_scaled"]) for row in subset]
    mean, sem = _mean_sem(values)
    return len(values), mean, sem


def main() -> int:
    """EN: entry point. CN: 入口。"""
    with DATA.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 14,
                         "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 11.5, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(8.66, 4.4), sharey=True)  # 22 cm wide
    table: list[list[object]] = []
    for ax, family in zip(axes, ("A", "B")):
        e1 = [_cell(rows, family, "E1", "sinkhorn", eps) for eps in EPS]
        e2 = [_cell(rows, family, "E2", "sinkhorn", eps) for eps in EPS]
        exact = _cell(rows, family, "E1", "exact")
        xs = np.asarray(EPS)
        ax.plot(xs, [cell[1] for cell in e1], color=BLUE, marker="o", markersize=7, lw=2.2,
                label="E1 — exact regret")
        ax.plot(xs, [cell[1] for cell in e2], color=ORANGE, marker="s", markersize=6.5, lw=2.2,
                label="E2 — entropic regret, true ε")
        ax.axhline(exact[1], color=GREY, ls=(0, (4, 3)), lw=1.6, label="E1 — exact observation")
        ax.set_xscale("log")
        ax.set_xticks(list(EPS))
        ax.set_xticklabels([f"{eps:g}" for eps in EPS])
        ax.minorticks_off()
        ax.set_xlim(0.008, 12.5)
        ax.set_ylim(0.0, 0.55)
        ax.set_xlabel("Sinkhorn ε")
        ax.set_title(f"Family {family}", pad=8)
        ax.tick_params(length=4)
        for x, cell in zip(xs, e1):
            table.append([family, "E1", f"{x:g}", cell[0], f"{cell[1]:.5f}", f"{cell[2]:.5f}"])
        for x, cell in zip(xs, e2):
            table.append([family, "E2", f"{x:g}", cell[0], f"{cell[1]:.5f}", f"{cell[2]:.5f}"])
        table.append([family, "E1", "exact", exact[0], f"{exact[1]:.5f}", f"{exact[2]:.5f}"])
        first = e1[0][1]
        ax.annotate(f"{first:.3f}", xy=(EPS[0], first), xytext=(6, 6), textcoords="offset points",
                    fontsize=12, color=BLUE,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0})
    axes[0].set_ylabel("double-centred cost error")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.10, right=0.99, top=0.90, bottom=0.25, wspace=0.08)
    png = HERE / "ITEM1_error_vs_eps_slide.png"
    pdf = HERE / "ITEM1_error_vs_eps_slide.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    with (HERE / "ITEM1_error_vs_eps_slide.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["family", "estimator", "eps", "n", "cost_rel_scaled_mean", "sem"])
        writer.writerows(table)
    print(f"wrote {png}\nwrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
