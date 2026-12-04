"""
EN: **Optional backup slide — Family B selection collapse at epsilon = 0.01.**

    A 6x6 matrix of true p against the p of the member that the fit selected, for the exact-regret estimator (E1)
    on Sinkhorn observations. Reads `ITEM1_PER_INSTANCE.csv`; nothing is retrained. The point is the contrast with
    the epsilon figure: E1 is confidently wrong — 119 of 120 fits pick the p = 4 member, and only the p = 4 row is
    correct.

    Run:
        python -m experiments.studies.iot.synthetic.cost_recovery_2d.item1_selection_slide

CN: **可选备份幻灯**：ε = 0.01 时 Family B 的选择塌缩。行为真实 p，列为所选成员的 p（E1、Sinkhorn 观测）。
    只读 `ITEM1_PER_INSTANCE.csv`。119/120 选中 p=4 成员，只有 p=4 那一行是对的。
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "ITEM1_PER_INSTANCE.csv"
P_VALUES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
EPS = 0.01
BLUE = "#0072B2"
GREEN = "#009E73"


def main() -> int:
    """EN: entry point. CN: 入口。"""
    with DATA.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    subset = [row for row in rows if row["family"] == "B" and row["estimator"] == "E1"
              and row["observation"] == "sinkhorn" and abs(float(row["eps"]) - EPS) < 1e-12]
    counts = Counter((float(row["p"]), float(row["selected_member"])) for row in subset)
    matrix = np.zeros((len(P_VALUES), len(P_VALUES)), dtype=int)
    for (true_p, member), count in counts.items():
        matrix[P_VALUES.index(true_p), int(member)] += count

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "font.size": 12,
                         "axes.titlesize": 13, "legend.fontsize": 11,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    for row in range(len(P_VALUES)):
        for column in range(len(P_VALUES)):
            value = matrix[row, column]
            ax.text(column, row, str(value), ha="center", va="center", fontsize=12,
                    color="white" if value > 0.6 * matrix.max() else "#1a1a1a")
        ax.add_patch(plt.Rectangle((row - 0.5, row - 0.5), 1, 1, fill=False, edgecolor=GREEN, lw=2.2))
    ax.set_xticks(range(len(P_VALUES)))
    ax.set_xticklabels([f"{p:g}" for p in P_VALUES])
    ax.set_yticks(range(len(P_VALUES)))
    ax.set_yticklabels([f"{p:g}" for p in P_VALUES])
    ax.set_xlabel("p of the selected member")
    ax.set_ylabel("true p")
    ax.set_title(f"Family B, ε = {EPS:g}: exact regret (E1) picks the same member", pad=10)
    ax.tick_params(length=0)
    total = int(matrix.sum())
    fig.text(0.02, 0.055, f"{matrix[:, -1].sum()}/{total} fits select the p = 4 member.", fontsize=11,
             color="#444444")
    fig.text(0.02, 0.015, f"Only the p = 4 row is correct; 20/{total} pass recovery.", fontsize=11,
             color="#444444")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.90, bottom=0.17)
    png = HERE / "ITEM1_selection_matrix_eps001.png"
    pdf = HERE / "ITEM1_selection_matrix_eps001.pdf"
    fig.savefig(png, dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    with (HERE / "ITEM1_selection_matrix_eps001.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true_p", *[f"member_{p:g}" for p in P_VALUES]])
        for p, row in zip(P_VALUES, matrix):
            writer.writerow([f"{p:g}", *[int(value) for value in row]])
    print(f"wrote {png}\nwrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
