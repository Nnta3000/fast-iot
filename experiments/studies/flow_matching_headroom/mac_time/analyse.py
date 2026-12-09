"""
EN: **Read the MAC time-point records, write a durable table and a self-explanatory figure.** No training and
    no resampling beyond the saved records. The figure is the plan difference against the `K=16` reference;
    the caption and one-row-per-point CSV live next to the study, the PNG is regenerable under `experiments/out`.

CN: **读取 MAC 时间点记录，写持久表格与自解释图。** 不训练，不重采样（除保存的记录外）。图是相对 `K=16` 参考的
    计划差异；caption 与逐点 CSV 放在 study 旁，PNG 在 `experiments/out` 下可重建。

    python -m experiments.studies.flow_matching_headroom.mac_time.analyse
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("experiments/out/flow_matching_headroom/mac_time")
STUDY = Path("experiments/studies/flow_matching_headroom/mac_time")
SUMMARY_CSV = STUDY / "summary.csv"
SUMMARY_MD = STUDY / "SUMMARY.md"
FIGURES = Path("experiments/figures/out")
METADATA = Path("experiments/figures/metadata")
FIGURE = FIGURES / "MacTime_plan_convergence.png"
CAPTION = METADATA / "MacTime_plan_convergence.caption.md"
FIGURE_CSV = METADATA / "MacTime_plan_convergence.csv"
MATERIAL_TOP1 = 0.8
MATERIAL_TV = 0.05


def _records() -> list[dict[str, object]]:
    """EN: saved records. CN: 已保存记录。"""
    path = OUT / "records.json"
    if not path.exists():
        raise SystemExit(f"missing {path}; run the diagnostic first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["records"])


def _key(row: dict[str, object]) -> tuple[str, int, str, int]:
    """EN: (instance,width,solver,K). CN: 同上。"""
    config = row["config"]  # type: ignore[index]
    return (str(row["geometry"]), int(config["width"]), str(config["solver"]), int(config["time_points"]))


def _table(rows: list[dict[str, object]]) -> None:
    """EN: print the full table. CN: 打印完整表。"""
    print("\n| instance | width | K | solver | entropy | top1 vs K16 | TV vs K16 | E[W2] | sampled MSD | distinct | W2 agree |")
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in sorted(rows, key=_key):
        metrics = row["metrics"]  # type: ignore[index]
        name, width, solver, k = _key(row)
        print(f"| {name} | {width} | {k} | {solver} | {metrics['plan_entropy']:.4f} | "
              f"{metrics['plan_top1_agreement']:.3f} | {metrics['plan_tv']:.4f} | "
              f"{metrics['expected_w2']:.4f} | {metrics['sampled_msd']:.4f} | "
              f"{metrics['sampled_distinct']:.3f} | {metrics['sampled_w2_agreement']:.3f} |")


def _summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """EN: K=2 vs K=16 comparison and material flags. CN: K=2 与 K=16 对比及 material 标记。"""
    table = {_key(row): row for row in rows}
    out: list[dict[str, object]] = []
    for key in sorted(table):
        name, width, solver, k = key
        if k != 2:
            continue
        endpoint = table[key]["metrics"]  # type: ignore[index]
        reference_key = (name, width, solver, 16)
        if reference_key not in table:
            continue
        reference = table[reference_key]["metrics"]  # type: ignore[index]
        material = float(endpoint["plan_top1_agreement"]) < MATERIAL_TOP1 or \
            float(endpoint["plan_tv"]) > MATERIAL_TV
        out.append({"instance": name, "width": width, "solver": solver,
                    "tv": float(endpoint["plan_tv"]),
                    "top1": float(endpoint["plan_top1_agreement"]),
                    "w2_endpoint": float(endpoint["expected_w2"]),
                    "w2_reference": float(reference["expected_w2"]),
                    "dw2": float(endpoint["expected_w2"]) - float(reference["expected_w2"]),
                    "msd_endpoint": float(endpoint["sampled_msd"]),
                    "msd_reference": float(reference["sampled_msd"]),
                    "material": material})
    return out


def _write_summary(rows: list[dict[str, object]], comparisons: list[dict[str, object]]) -> None:
    """EN: durable CSV and Markdown. CN: 持久 CSV 与 Markdown。"""
    fields = ["instance", "width", "seed", "time_points", "solver", "plan_entropy",
              "plan_top1_agreement", "plan_tv", "expected_mac", "expected_w2", "sampled_distinct",
              "sampled_msd", "sampled_w2_agreement", "cost_mean", "cost_std", "sinkhorn_iters"]
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for row in sorted(rows, key=_key):
            metrics = row["metrics"]  # type: ignore[index]
            config = row["config"]  # type: ignore[index]
            writer.writerow([row["geometry"], config["width"], row["draw"], config["time_points"],
                             config["solver"], metrics["plan_entropy"], metrics["plan_top1_agreement"],
                             metrics["plan_tv"], metrics["expected_mac"], metrics["expected_w2"],
                             metrics["sampled_distinct"], metrics["sampled_msd"],
                             metrics["sampled_w2_agreement"], metrics["cost_mean"], metrics["cost_std"],
                             metrics["sinkhorn_iters"]])
    commit = str(rows[0]["config"]["commit"])  # type: ignore[index]
    instances = sorted({str(row["geometry"]) for row in rows})
    widths = sorted({int(row["config"]["width"]) for row in rows})  # type: ignore[index]
    pool = int(rows[0]["config"]["pool"])  # type: ignore[index]
    lines = [
        "# MAC time-integration diagnostic",
        "",
        f"**Status: {time.strftime('%Y-%m-%d')}.** Read from `{OUT / 'records.json'}`; no training. "
        f"Commit `{commit}`.",
        "",
        "## Question",
        "",
        "The paper replaces the time expectation in the MAC cost with a two-point average at `t=0` and `t=1`. "
        "For a fixed 2-D `mac_full` checkpoint, does a K-point trapezoid integral change the coupling?",
        "",
        "## Protocol",
        "",
        f"- instances: `{', '.join(instances)}`; widths: `{widths}`; seed: `{int(rows[0]['draw'])}`; fixed pool: `{pool}`.",
        "- cost: `B x B` MAC error on uniform trapezoid nodes `K = 2, 4, 8, 16`; `K=2` is the endpoint average.",
        "- plans: Sinkhorn with `reg = 0.1`, 300 iterations (the `mac_full` setting) and exact EMD.",
        "- reference: the `K=16` plan of the same solver; `top1` and `TV` are measured against it.",
        "- `E[W2]`: the exact squared-Euclidean W2 cost under the plan; `sampled MSD` and `distinct` are from "
        "five fixed-seed samples of the plan.",
        "",
        "## K=2 versus K=16",
        "",
        "| instance | width | solver | TV | top-1 | E[W2] K=2 | E[W2] K=16 | dW2 | MSD K=2 | MSD K=16 | material |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in comparisons:
        lines.append(f"| {row['instance']} | {row['width']} | {row['solver']} | {float(row['tv']):.4f} | "
                     f"{float(row['top1']):.3f} | {float(row['w2_endpoint']):.4f} | "
                     f"{float(row['w2_reference']):.4f} | {float(row['dw2']):+.4f} | "
                     f"{float(row['msd_endpoint']):.4f} | {float(row['msd_reference']):.4f} | "
                     f"{'yes' if row['material'] else 'no'} |")
    material = [row for row in comparisons if row["material"]]
    if comparisons:
        max_tv = max(float(row["tv"]) for row in comparisons)
        min_top1 = min(float(row["top1"]) for row in comparisons)
        lines += ["", "## Measurement", "",
                  f"- maximum `K=2` total variation against `K=16`: **{max_tv:.4f}**.",
                  f"- minimum `K=2` top-1 agreement against `K=16`: **{min_top1:.3f}**.",
                  f"- the pre-set material-difference rule (`top-1 < {MATERIAL_TOP1}` or `TV > {MATERIAL_TV}`) "
                  f"fires for **{len(material)}/{len(comparisons)}** (instance, width, solver) cells.",
                  "", "By solver:", "",
                  "| solver | max TV | min top-1 | material cells |",
                  "| --- | ---: | ---: | ---: |"]
        for solver in sorted({str(row["solver"]) for row in comparisons}):
            subset = [row for row in comparisons if row["solver"] == solver]
            lines.append(f"| {solver} | {max(float(row['tv']) for row in subset):.4f} | "
                         f"{min(float(row['top1']) for row in subset):.3f} | "
                         f"{sum(bool(row['material']) for row in subset)}/{len(subset)} |")
        lines.append("")
        if material:
            lines += ["**Hypothesis (untested).** The endpoint average may still be adequate for training even "
                      "where the plan differs; the next step is a short 2-D training run with the K-point cost, "
                      "not a performance claim from this table.", ""]
        else:
            lines += ["**Hypothesis (untested).** The endpoint average is not the first-order confound on this "
                      "pool; the MAC objective itself is the more likely issue.", ""]
    lines += ["## Full table", "",
              f"All rows are in `{SUMMARY_CSV}`; the raw records are in `{OUT / 'records.json'}`.", "",
              "## Figure", "",
              f"`{FIGURE}`; caption and one-row-per-point CSV in `{METADATA}`.", ""]
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {SUMMARY_MD}")


def _figure(rows: list[dict[str, object]]) -> None:
    """EN: two panels of plan difference against K=16, with caption and CSV. CN: 相对 K=16 的两面板计划差异图。"""
    table = {_key(row): row for row in rows}
    groups: dict[tuple[str, int, str], list[tuple[int, float, float, float, float]]] = {}
    for key, row in table.items():
        name, width, solver, k = key
        metrics = row["metrics"]  # type: ignore[index]
        groups.setdefault((name, width, solver), []).append(
            (k, float(metrics["plan_tv"]), float(metrics["plan_top1_agreement"]),
             float(metrics["expected_w2"]), float(metrics["sampled_msd"])))
    colors = {("checkerboard4", 16): "tab:blue", ("checkerboard4", 64): "tab:orange",
              ("gaussians25", 16): "tab:green", ("gaussians25", 64): "tab:red"}
    figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.6))
    handles = []
    labels = []
    for (name, width, solver), values in sorted(groups.items()):
        values = sorted(values)
        ks = [v[0] for v in values]
        tv = [v[1] for v in values]
        top1 = [v[2] for v in values]
        style = "-" if solver == "sinkhorn" else "--"
        marker = "o" if solver == "sinkhorn" else "s"
        color = colors.get((name, width), "black")
        line, = axes[0].plot(ks, tv, style, marker=marker, color=color, linewidth=1.5, markersize=4)
        axes[1].plot(ks, top1, style, marker=marker, color=color, linewidth=1.5, markersize=4)
        handles.append(line)
        labels.append(f"{name} w{width} {solver}")
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks([2, 4, 8, 16])
        axis.set_xticklabels(["2", "4", "8", "16"])
        axis.set_xlabel("time points K (trapezoid)")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel("total variation vs K=16")
    axes[1].set_ylabel("top-1 agreement vs K=16")
    axes[1].set_ylim(0.0, 1.05)
    figure.suptitle("MAC plan convergence in time points", fontsize=11)
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    figure.text(0.5, 0.01,
                f"B={int(rows[0]['config']['pool'])}, seed {int(rows[0]['draw'])}, fixed pool; 10k-step "
                "mac_full EMA; Sinkhorn reg=0.1/300; exact EMD; K=16 reference.",
                ha="center", fontsize=7)
    figure.tight_layout(rect=(0, 0.10, 1, 0.93))
    FIGURES.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE, dpi=150, facecolor="white")
    plt.close(figure)
    with FIGURE_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance", "width", "solver", "K", "plan_tv", "plan_top1_agreement",
                         "expected_w2", "sampled_msd"])
        for (name, width, solver), values in sorted(groups.items()):
            for k, tv, top1, w2, msd in sorted(values):
                writer.writerow([name, width, solver, k, tv, top1, w2, msd])
    caption = (
        f"# MacTime_plan_convergence\n\n"
        f"Instances: {', '.join(sorted({str(row['geometry']) for row in rows}))}; widths: "
        f"{sorted({int(row['config']['width']) for row in rows})}; seed: {int(rows[0]['draw'])}.\n\n"
        "Method: 10,000-step 2-D `mac_full` evaluation EMA; fixed pool of 128 points; `B x B` MAC cost on a "
        "uniform trapezoid grid; Sinkhorn `reg=0.1`, 300 iterations (solid) and exact EMD (dashed).\n\n"
        "Axes: x = number of time points K (2, 4, 8, 16; log2); left y = total variation against the K=16 "
        "plan of the same solver; right y = top-1 column agreement against that plan. K=16 is the reference, "
        "so its TV is 0 and its top-1 agreement is 1 by construction.\n\n"
        f"Sources: `{OUT / 'records.json'}`; one row per plotted point in `{FIGURE_CSV}`. The PNG is regenerable "
        f"from the committed script at `{FIGURE}`.\n\n"
        "Conventions: solid line and circles = Sinkhorn; dashed line and squares = EMD; one colour per "
        "instance/width. No takeaway is encoded in the caption.\n")
    CAPTION.write_text(caption, encoding="utf-8")
    print(caption)
    print(f"wrote {FIGURE}, {FIGURE_CSV}, {CAPTION}")


def main() -> int:
    """EN: entry point. CN: 入口。"""
    rows = _records()
    _table(rows)
    comparisons = _summary(rows)
    _write_summary(rows, comparisons)
    _figure(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
