"""
EN: **Item 1 summary: exact vs Sinkhorn recovery.** Recompute all means from per-instance rows; write a report and
    an error-vs-eps figure. No fits here.

CN: **Item 1 汇总：exact vs Sinkhorn 恢复。** 从逐实例行重算均值，写报告与 error-vs-eps 图。不拟合。

    python -m experiments.studies.iot.synthetic.cost_recovery_2d.analyse
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("experiments/out/cost_recovery_2d")
EPS = (0.01, 0.1, 1.0, 10.0)
RECOVERED_COST = 0.05
RECOVERED_PLAN = 0.05


def load() -> list[dict[str, str]]:
    """EN: per-instance rows. CN: 逐实例行。"""
    with (OUT / "recovery_2d.csv").open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _mean(values: list[float]) -> float:
    """EN: mean. CN: 均值。"""
    return float(np.mean(values)) if values else float("nan")


def _sem(values: list[float]) -> float:
    """EN: SEM. CN: 标准误。"""
    return float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else float("nan")


def _recovered(row: dict[str, str]) -> bool:
    """EN: frozen footnote rule. CN: 冻结的 footnote 判据。"""
    ok = float(row["cost_rel_scaled"]) < RECOVERED_COST and float(row["plan_cost_rel_fresh"]) < RECOVERED_PLAN
    if row["family"] == "B":
        ok = ok and float(row["selected_true"]) > 0.5
    return ok


def _aggregate(rows: list[dict[str, str]], family: str, observation: str, estimator: str,
               eps: float | None = None) -> dict[str, float]:
    """EN: aggregate one cell. CN: 聚合一个 cell。"""
    subset = [row for row in rows if row["family"] == family and row["observation"] == observation
              and row["estimator"] == estimator]
    if eps is not None:
        subset = [row for row in subset if abs(float(row["eps"]) - eps) < 1e-12]
    elif observation == "exact":
        subset = [row for row in subset if float(row["eps"]) < 0]
    return {"n": float(len(subset)),
            "cost": _mean([float(row["cost_rel_scaled"]) for row in subset]),
            "cost_sem": _sem([float(row["cost_rel_scaled"]) for row in subset]),
            "plan": _mean([float(row["plan_cost_rel_fresh"]) for row in subset]),
            "plan_sem": _sem([float(row["plan_cost_rel_fresh"]) for row in subset]),
            "obs": _mean([float(row["plan_rel_obs"]) for row in subset]),
            "recovered": _mean([float(_recovered(row)) for row in subset])}


def main() -> int:
    """EN: entry point. CN: 入口。"""
    rows = load()
    report = ["# Item 1 — exact vs Sinkhorn cost recovery", "",
              "n=100; 20 instances per cell; Family A Mahalanobis (rank 3, trace-1), Family B six distance powers "
              "(rank 6); 2-D points, non-uniform Dirichlet marginals. Recovered footnote rule: cost<0.05, fresh plan "
              "cost<0.05, and Family B selects the true member.", "",
              "## Error vs eps", "",
              "| family | observation | estimator | eps | n | cost error | plan cost (fresh) | plan error (obs) | recovered |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for family in ("A", "B"):
        for estimator in ("E1", "E2"):
            cell = _aggregate(rows, family, "exact", estimator)
            if cell["n"]:
                report.append(f"| {family} | exact | {estimator} | — | {cell['n']:.0f} | "
                              f"{cell['cost']:.3f}±{cell['cost_sem']:.3f} | {cell['plan']:.3f}±{cell['plan_sem']:.3f} | "
                              f"{cell['obs']:.3f} | {cell['recovered']:.2f} |")
            for eps in EPS:
                cell = _aggregate(rows, family, "sinkhorn", estimator, eps)
                if cell["n"]:
                    report.append(f"| {family} | sinkhorn | {estimator} | {eps:g} | {cell['n']:.0f} | "
                                  f"{cell['cost']:.3f}±{cell['cost_sem']:.3f} | {cell['plan']:.3f}±{cell['plan_sem']:.3f} | "
                                  f"{cell['obs']:.3f} | {cell['recovered']:.2f} |")
    report += ["", "## Family B member selection", "",
               "| estimator | p | observation | eps | selected true | selected member |", "| --- | ---: | --- | ---: | ---: | --- |"]
    for estimator in ("E1", "E2"):
        for p in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            for observation in ("exact", "sinkhorn"):
                eps_values = [None] if observation == "exact" else list(EPS)
                for eps in eps_values:
                    subset = [row for row in rows if row["family"] == "B" and abs(float(row["p"]) - p) < 1e-12
                              and row["estimator"] == estimator and row["observation"] == observation]
                    if eps is not None:
                        subset = [row for row in subset if abs(float(row["eps"]) - eps) < 1e-12]
                    if subset:
                        member = _mean([float(r["selected_member"]) for r in subset])
                        report.append(f"| {estimator} | {p:g} | {observation} | "
                                      f"{'—' if eps is None else f'{eps:g}'} | "
                                      f"{_mean([float(r['selected_true']) for r in subset]):.2f} | {member:.2f} |")
    report += ["", "## Double-centred ranks", "",
               "- Family A: **3** feature columns (dx², dxdy, dy²), rank 3; trace normalization leaves two effective "
               "shape parameters.",
               "- Family B: **6** distance-power columns, rank 6; no identical pair.",
               "", "## Notes", "",
               "- Family B optimiser starts at the uniform simplex point and each of the six vertices; this is a "
               "global multi-start, not knowledge of the generating vertex.",
               "- Exact observations are E1-only (E2 needs a true eps).",
               "- No CIFAR, learned neural cost, or threshold tuning is involved."]
    text = "\n".join(line for line in report if line is not None) + "\n"
    (OUT / "ITEM1_REPORT.md").write_text(text, encoding="utf-8")
    # Figure: mean cost error vs eps, E1/E2, Family A/B.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, family in zip(axes, ("A", "B")):
        for estimator, marker in (("E1", "o"), ("E2", "s")):
            values = []
            for eps in EPS:
                cell = _aggregate(rows, family, "sinkhorn", estimator, eps)
                values.append(cell["cost"])
            ax.plot(EPS, values, marker=marker, label=estimator)
        exact = _aggregate(rows, family, "exact", "E1")
        if exact["n"]:
            ax.axhline(exact["cost"], color="grey", linestyle="--", linewidth=1, label="E1 exact obs")
        ax.set_xscale("log")
        ax.set_xlabel("Sinkhorn epsilon")
        ax.set_title(f"Family {family}")
        ax.set_ylabel("double-centred cost error")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "item1_error_vs_eps.png", dpi=160, facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT / 'ITEM1_REPORT.md'} and {OUT / 'item1_error_vs_eps.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
