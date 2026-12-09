"""
EN: **Read the inner cost-step records, write the durable table and the S-versus-metric figure.** No training.
    The table compares the NFE-4 primary metric and exact W2 at `S=1,2,5,10`, fixed LR and matched effective
    LR. The figure and its caption are regenerable from the saved records.

CN: **读取内层 cost-step 记录，写持久表与 S–指标图。** 不训练。表比较 `S=1,2,5,10` 的 NFE-4 主指标与 exact W2，
    固定学习率与匹配有效学习率。图与 caption 可由保存记录重建。

    python -m experiments.studies.flow_matching_headroom.cost_steps.analyse
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("experiments/out/flow_matching_headroom/cost_steps")
STUDY = Path("experiments/studies/flow_matching_headroom/cost_steps")
SUMMARY_CSV = STUDY / "summary.csv"
SUMMARY_MD = STUDY / "SUMMARY.md"
FIGURES = Path("experiments/figures/out")
METADATA = Path("experiments/figures/metadata")
FIGURE = FIGURES / "CostSteps_flow_iteration.png"
CAPTION = METADATA / "CostSteps_flow_iteration.caption.md"
FIGURE_CSV = METADATA / "CostSteps_flow_iteration.csv"


def _records() -> list[dict[str, object]]:
    """EN: all saved run records. CN: 所有保存的运行记录。"""
    files = sorted(OUT.glob("*/records.json"))
    if not files:
        raise SystemExit(f"missing {OUT}/*/records.json; run the diagnostic first")
    rows: list[dict[str, object]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.extend(payload["records"])
    return rows


def _key(row: dict[str, object]) -> tuple[str, str, int, int]:
    """EN: (instance, arm, seed, nfe). CN: 同上。"""
    return (str(row["geometry"]), str(row["arm"]), int(row["draw"]), int(row["config"]["nfe"]))  # type: ignore[index]


def _mean(values: list[float]) -> float:
    """EN: arithmetic mean. CN: 算术平均。"""
    return float(statistics.fmean(values)) if values else float("nan")


def _table(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """EN: one compact row per (instance, arm, seed). CN: 每个 (instance,arm,seed) 一行。"""
    table = {_key(row): row for row in rows}
    out: list[dict[str, object]] = []
    groups: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    for key, row in table.items():
        groups.setdefault(key[:3], []).append(row)
    for (instance, arm, seed), group in sorted(groups.items()):
        nfe4 = next((row for row in group if int(row["config"]["nfe"]) == 4), None)  # type: ignore[index]
        summary = next((row for row in group if int(row["config"]["nfe"]) == 0), None)  # type: ignore[index]
        if nfe4 is None or summary is None:
            continue
        metrics = nfe4["metrics"]  # type: ignore[index]
        stats = summary["metrics"]  # type: ignore[index]
        config = nfe4["config"]  # type: ignore[index]
        out.append({"instance": instance, "arm": arm, "seed": seed,
                    "steps": int(config["cost_steps"]), "lr": float(config["cost_lr"]),
                    "primary": float(metrics["in_support"] if instance == "checkerboard4"
                                     else metrics["coverage"]),
                    "exact_w2": float(metrics["exact_w2"]),
                    "drift_mean": float(stats["drift_mean"]),
                    "entropy_mean": float(stats["plan_entropy_mean"]),
                    "distinct_mean": float(stats["plan_distinct_mean"]),
                    "train_seconds": float(stats["train_seconds"])})
    return out


def _print_table(table: list[dict[str, object]]) -> None:
    """EN: print the per-arm table with deltas against the S=1 fixed-LR baseline. CN: 打印逐臂表及相对 S=1 的差。"""
    print("\n| instance | arm | S | lr | NFE4 primary | d primary | exact W2 | d exact W2 | drift | entropy | distinct | train s |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for instance in sorted({str(row["instance"]) for row in table}):
        subset = [row for row in table if row["instance"] == instance]
        baseline = next((row for row in subset if int(row["steps"]) == 1 and abs(float(row["lr"]) - 1e-3) < 1e-12),
                        None)
        base_primary = float(baseline["primary"]) if baseline else float("nan")
        base_w2 = float(baseline["exact_w2"]) if baseline else float("nan")
        for row in sorted(subset, key=lambda item: (float(item["lr"]), int(item["steps"]))):
            dp = float(row["primary"]) - base_primary
            dw = float(row["exact_w2"]) - base_w2
            print(f"| {instance} | {row['arm']} | {row['steps']} | {float(row['lr']):g} | "
                  f"{float(row['primary']):.4f} | {dp:+.4f} | {float(row['exact_w2']):.4f} | {dw:+.4f} | "
                  f"{float(row['drift_mean']):.4f} | {float(row['entropy_mean']):.4f} | "
                  f"{float(row['distinct_mean']):.4f} | {float(row['train_seconds']):.0f} |")


def _write_summary(table: list[dict[str, object]], records: list[dict[str, object]]) -> None:
    """EN: durable CSV and Markdown. CN: 持久 CSV 与 Markdown。"""
    fields = ["instance", "arm", "seed", "steps", "cost_lr", "nfe", "in_support", "coverage", "exact_w2",
              "sliced_w2", "straightness", "drift_mean", "plan_entropy_mean", "plan_distinct_mean",
              "train_seconds"]
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for row in sorted(records, key=_key):
            config = row["config"]  # type: ignore[index]
            metrics = row["metrics"]  # type: ignore[index]
            writer.writerow([row["geometry"], row["arm"], row["draw"], config["cost_steps"],
                             config["cost_lr"], config["nfe"], metrics.get("in_support", ""),
                             metrics.get("coverage", ""), metrics.get("exact_w2", ""),
                             metrics.get("sliced_w2", ""), metrics.get("straightness", ""),
                             metrics.get("drift_mean", ""), metrics.get("plan_entropy_mean", ""),
                             metrics.get("plan_distinct_mean", ""), metrics.get("train_seconds", "")])
    commit = str(records[0]["config"]["commit"])  # type: ignore[index]
    instances = sorted({str(row["instance"]) for row in table})
    lines = [
        "# Cost steps per flow iteration",
        "",
        f"**Status: {time.strftime('%Y-%m-%d')}.** Read from `{OUT}/*/records.json`; no training. Commit `{commit}`.",
        "",
        "## Question",
        "",
        "The 2-D learned-cost loop updates the cost once per flow-matching step. Is one update sufficient, or do "
        "`S=2,5,10` inner cost steps change the NFE-4 metrics? The matched-LR arms separate the number of steps "
        "from the effective learning rate.",
        "",
        "## Protocol",
        "",
        f"- instances: `{', '.join(instances)}`; width `16`; seed `0`; 10,000 flow steps.",
        "- cost: full 2-D Mahalanobis, penalty `1e-2`, 50 unrolled Sinkhorn iterations, plan pool `128`, batch `256`.",
        "- arms: fixed LR `1e-3` at `S=1,2,5,10`; matched effective LR `S=5, lr=2e-4` and `S=10, lr=1e-4`.",
        "- the flow step uses the plan recomputed after the `S` cost updates.",
        "- pre-set screen: a gain is interesting only if NFE-4 primary improves by >0.05 and exact W2 does not "
        "worsen by >0.05; the matched-LR arm must show it. One seed, so no credit.",
        "",
        "## Table",
        "",
        "| instance | arm | S | lr | NFE4 primary | d primary | exact W2 | d exact W2 | drift | entropy | distinct | train s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for instance in instances:
        subset = [row for row in table if row["instance"] == instance]
        baseline = next((row for row in subset if int(row["steps"]) == 1 and abs(float(row["lr"]) - 1e-3) < 1e-12),
                        None)
        base_primary = float(baseline["primary"]) if baseline else float("nan")
        base_w2 = float(baseline["exact_w2"]) if baseline else float("nan")
        for row in sorted(subset, key=lambda item: (float(item["lr"]), int(item["steps"]))):
            lines.append(f"| {instance} | {row['arm']} | {row['steps']} | {float(row['lr']):g} | "
                         f"{float(row['primary']):.4f} | {float(row['primary']) - base_primary:+.4f} | "
                         f"{float(row['exact_w2']):.4f} | {float(row['exact_w2']) - base_w2:+.4f} | "
                         f"{float(row['drift_mean']):.4f} | {float(row['entropy_mean']):.4f} | "
                         f"{float(row['distinct_mean']):.4f} | {float(row['train_seconds']):.0f} |")
    lines += ["", "## Measurement", ""]
    for instance in instances:
        subset = [row for row in table if row["instance"] == instance]
        baseline = next((row for row in subset if int(row["steps"]) == 1 and abs(float(row["lr"]) - 1e-3) < 1e-12),
                        None)
        if baseline is None:
            continue
        fixed = [row for row in subset if int(row["steps"]) > 1 and abs(float(row["lr"]) - 1e-3) < 1e-12]
        matched = [row for row in subset if abs(float(row["lr"]) - 1e-3) >= 1e-12]
        best_fixed = max(fixed, key=lambda row: float(row["primary"])) if fixed else None
        best_matched = max(matched, key=lambda row: float(row["primary"])) if matched else None
        lines.append(f"- `{instance}`: S=1 primary `{float(baseline['primary']):.4f}`, exact W2 "
                     f"`{float(baseline['exact_w2']):.4f}`.")
        if best_fixed is not None:
            lines.append(f"  best fixed-LR S>1: `{best_fixed['arm']}` primary "
                         f"`{float(best_fixed['primary']):.4f}` "
                         f"({float(best_fixed['primary']) - float(baseline['primary']):+.4f}), exact W2 "
                         f"`{float(best_fixed['exact_w2']):.4f}` "
                         f"({float(best_fixed['exact_w2']) - float(baseline['exact_w2']):+.4f}).")
        if best_matched is not None:
            lines.append(f"  best matched-LR arm: `{best_matched['arm']}` primary "
                         f"`{float(best_matched['primary']):.4f}` "
                         f"({float(best_matched['primary']) - float(baseline['primary']):+.4f}), exact W2 "
                         f"`{float(best_matched['exact_w2']):.4f}` "
                         f"({float(best_matched['exact_w2']) - float(baseline['exact_w2']):+.4f}).")
    lines += ["", "**Hypothesis (untested).** If a fixed-LR gain disappears under the matched effective LR, the "
              "gain is the larger effective step, not the extra inner steps. If the matched arm is also flat, one "
              "cost step is sufficient at this scale; if both improve, more inner optimization helps. One seed; "
              "no performance credit.", "",
              "## Figure", "",
              f"`{FIGURE}`; caption and one-row-per-point CSV in `{METADATA}`.", ""]
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {SUMMARY_MD}")


def _figure(table: list[dict[str, object]]) -> None:
    """EN: 2x2 figure: primary and exact W2 versus S, fixed and matched LR. CN: 2×2 图：主指标与 exact W2 对 S。"""
    instances = sorted({str(row["instance"]) for row in table})
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.0))
    colors = {"checkerboard4": "tab:blue", "gaussians25": "tab:orange"}
    plotted: list[tuple[object, ...]] = []
    handles = []
    for row_index, instance in enumerate(instances):
        subset = [row for row in table if row["instance"] == instance]
        baseline = next((row for row in subset if int(row["steps"]) == 1 and abs(float(row["lr"]) - 1e-3) < 1e-12),
                        None)
        if baseline is None:
            continue
        fixed = [row for row in subset if abs(float(row["lr"]) - 1e-3) < 1e-12]
        matched = [row for row in subset if abs(float(row["lr"]) - 1e-3) >= 1e-12]
        fixed = sorted(fixed, key=lambda row: int(row["steps"]))
        matched = sorted([baseline, *matched], key=lambda row: int(row["steps"]))
        color = colors.get(instance, "black")
        for column, metric in ((0, "primary"), (1, "exact_w2")):
            axis = axes[row_index, column]
            fixed_line, = axis.plot([int(row["steps"]) for row in fixed], [float(row[metric]) for row in fixed],
                                    "-o", color=color, linewidth=1.5, markersize=4)
            matched_line, = axis.plot([int(row["steps"]) for row in matched],
                                      [float(row[metric]) for row in matched], "--s", color=color,
                                      linewidth=1.3, markersize=4)
            axis.set_xscale("log")
            axis.set_xticks([1, 2, 5, 10])
            axis.set_xticklabels(["1", "2", "5", "10"])
            axis.grid(True, alpha=0.25)
            axis.set_xlabel("inner cost steps S (log)")
            if column == 0:
                axis.set_ylabel("NFE-4 in-support" if instance == "checkerboard4" else "NFE-4 coverage")
            else:
                axis.set_ylabel("NFE-4 exact W2 (lower better)")
            for row in fixed:
                plotted.append((instance, row["arm"], int(row["steps"]), float(row["lr"]), "fixed", metric,
                                float(row[metric])))
            for row in matched:
                plotted.append((instance, row["arm"], int(row["steps"]), float(row["lr"]), "matched", metric,
                                float(row[metric])))
        handles.extend([plt.Line2D([], [], color=color, linestyle="-", marker="o", label=f"{instance} fixed LR"),
                        plt.Line2D([], [], color=color, linestyle="--", marker="s", label=f"{instance} matched LR")])
    figure.suptitle("Cost steps per flow iteration", fontsize=11)
    figure.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
    figure.text(0.5, 0.01, "width 16; seed 0; 10k flow steps; maha penalty 1e-2; plan pool 128; batch 256; "
                "fixed lr 1e-3 vs matched lr 1e-3/S; NFE 4.",
                ha="center", fontsize=7)
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    FIGURES.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=150, facecolor="white")
    plt.close(figure)
    with FIGURE_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance", "arm", "S", "lr", "condition", "metric", "value"])
        writer.writerows(plotted)
    caption = (
        "# CostSteps_flow_iteration\n\n"
        "Instances: checkerboard4 and gaussians25; width 16; seed 0; 10,000 flow steps.\n\n"
        "Method: 2-D full-Mahalanobis learned cost, penalty 1e-2, 50 unrolled Sinkhorn iterations, plan pool "
        "128, batch 256. The flow step uses the plan recomputed after the S cost updates.\n\n"
        "Axes: x = inner cost steps S (1, 2, 5, 10; log); left y = NFE-4 in-support (checkerboard4) or coverage "
        "(gaussians25); right y = NFE-4 exact W2. Solid circles = fixed cost LR 1e-3; dashed squares = matched "
        "effective LR 1e-3/S. The S=1 point is shared by both conditions.\n\n"
        f"Sources: `{OUT}/*/records.json`; one row per plotted point in `{FIGURE_CSV}`. The PNG is regenerable "
        f"from the committed script at `{FIGURE}`.\n\n"
        "No takeaway is encoded in the caption; one seed is a screen, not a credited result.\n")
    CAPTION.write_text(caption, encoding="utf-8")
    print(caption)
    print(f"wrote {FIGURE}, {FIGURE_CSV}, {CAPTION}")


def main() -> int:
    """EN: entry point. CN: 入口。"""
    rows = _records()
    table = _table(rows)
    _print_table(table)
    _write_summary(table, rows)
    _figure(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
