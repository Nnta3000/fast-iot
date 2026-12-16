"""
EN: **Two overlaid bar series for the 8-Gaussians grid: energy and sliced W2, one loss per category.**

    Energy EMA is read on the left log axis, sliced W2 EMA on the right linear axis, and both axes start at their
    floor (energy floor 0.00120, W2 floor 0.0962), so each bar shows the excess over the finite-sample floor. The
    arms are ordered pure/hybrid pairs adjacent.

    Reads `eight_gaussians_grid.csv`; writes `energy_w2_bars.png` (300 dpi), `.pdf` and `.csv` next to it.

    Run:
        python -m experiments.studies.one_step.eight_gaussians_grid.plot_bars

CN: **8-Gaussians 网格的两组叠加柱：能量与 sliced W2**。左轴 log 能量 EMA、右轴线性 W2 EMA，两轴原点都取各自的
    有限样本下限（能量 0.00120，W2 0.0962），柱高即超出下限的部分；纯臂与混合臂相邻排列。
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("experiments/out/one_step/eight_gaussians_grid")
CSV_IN = OUT / "eight_gaussians_grid.csv"
ORDER = ("Drift", "pMF+Drift", "IntermediateDrift", "pMF+IntermediateDrift",
         "IntermediateMultiDrift", "pMF+IntermediateMultiDrift", "pMF")
BLUE = "#4060c0"
ORANGE = "#ff8020"


def _load() -> list[dict[str, str]]:
    """EN: the study table, one row per arm. CN: 每个臂一行的研究表。"""
    with CSV_IN.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_arm = {row["arm"]: row for row in rows}
    missing = [arm for arm in ORDER if arm not in by_arm]
    if missing:
        raise SystemExit(f"missing arms in {CSV_IN}: {missing}")
    return [by_arm[arm] for arm in ORDER]


def main() -> int:
    """EN: entry point. CN: 入口。"""
    rows = _load()
    arms = [row["arm"] for row in rows]
    energy = np.asarray([float(row["energy_ema"]) for row in rows])
    w2 = np.asarray([float(row["sliced_w2_ema"]) for row in rows])
    e_floor = float(rows[0]["energy_floor"])
    w_floor = float(rows[0]["sliced_w2_floor"])
    x = np.arange(len(arms))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 12,
                         "xtick.labelsize": 10, "ytick.labelsize": 10.5, "legend.fontsize": 10,
                         "axes.spines.top": False, "figure.facecolor": "white", "savefig.facecolor": "white"})
    fig, ax_l = plt.subplots(figsize=(11.0, 5.6))
    ax_r = ax_l.twinx()

    bars_energy = ax_l.bar(x, energy - e_floor, bottom=e_floor, width=0.78, color=BLUE, alpha=0.42, zorder=1)
    bars_w2 = ax_r.bar(x, w2 - w_floor, bottom=w_floor, width=0.40, color=ORANGE, alpha=0.95, zorder=2)

    ax_l.set_yscale("log")
    ax_l.set_ylim(e_floor, float(energy.max()) * 1.5)
    ax_r.set_ylim(w_floor, float(w2.max()) * 1.18)
    ax_l.set_yticks([e_floor, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
    ax_l.set_yticklabels(["floor\n0.0012", "0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.4"])
    ax_l.minorticks_off()
    ax_r.set_yticks([w_floor, 0.2, 0.4, 0.6])
    ax_r.set_yticklabels(["floor\n0.096", "0.2", "0.4", "0.6"])
    ax_l.set_axisbelow(True)
    ax_r.set_axisbelow(True)

    ax_l.set_xticks(x)
    ax_l.set_xticklabels(arms, rotation=24, ha="right")
    ax_l.set_ylabel("energy EMA  (lower is better ↓)", color=BLUE)
    ax_r.set_ylabel("sliced W2 EMA  (lower is better ↓)", color=ORANGE)
    ax_l.tick_params(axis="y", colors=BLUE)
    ax_r.tick_params(axis="y", colors=ORANGE)
    ax_l.tick_params(axis="x", length=3)
    ax_l.spines["left"].set_color(BLUE)
    ax_r.spines["right"].set_color(ORANGE)
    ax_r.spines["left"].set_visible(False)

    # EN: value labels above each bar; the W2 label is pushed higher when the two tops are close (pMF).
    # CN: 数值标在柱顶；两根柱顶接近时（pMF）把 W2 标签再抬高。
    span_l = np.log(float(energy.max()) * 1.5) - np.log(e_floor)
    span_r = float(w2.max()) * 1.18 - w_floor
    for i in range(len(arms)):
        tall_l = (np.log(energy[i]) - np.log(e_floor)) / span_l
        tall_r = (w2[i] - w_floor) / span_r
        ax_l.annotate(f"{energy[i]:.3g}", xy=(x[i], energy[i]), xytext=(-2, 5), textcoords="offset points",
                      ha="center", fontsize=9.5, color=BLUE, zorder=4)
        shift = 5 if abs(tall_l - tall_r) > 0.06 else 5 + 13
        ax_r.annotate(f"{w2[i]:.3f}", xy=(x[i], w2[i]), xytext=(2, shift), textcoords="offset points",
                      ha="center", fontsize=9.5, color=ORANGE, zorder=4)

    ax_l.legend([bars_energy, bars_w2],
                ["energy EMA (left, log; origin = floor)", "sliced W2 EMA (right; origin = floor)"],
                loc="upper left", frameon=False, fontsize=10)
    ax_l.set_title("8 Gaussians: energy and sliced W2 by arm (EMA, axis origin = floor)", fontsize=13, loc="left")
    fig.text(0.01, 0.015,
             "one shared parameter set: seed 0 · 5,000 steps · batch 256 · 128×3 SiLU MLP · Adam 1e-3 · "
             "floors: energy 0.00120, W2 0.09619",
             fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    png, pdf = OUT / "energy_w2_bars.png", OUT / "energy_w2_bars.pdf"
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)

    with (OUT / "energy_w2_bars.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "energy_ema", "energy_floor", "sliced_w2_ema", "sliced_w2_floor"])
        for row in rows:
            writer.writerow([row["arm"], row["energy_ema"], row["energy_floor"], row["sliced_w2_ema"],
                             row["sliced_w2_floor"]])
    print(f"wrote {png}\nwrote {pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
