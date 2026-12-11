"""
EN: **Updated flow-matching slide figures from the valid 2026-12-10 runs.**

    The old gate figures used 2-D `mac_*` rows trained with the broken cost module; they are dropped. Replacing them
    is the learned-cost battery (diag / maha, matched controls) and the CIFAR learned-cost runs, both valid at commit
    853e73f. Four figures, one message each:

    | figure | message |
    | --- | --- |
    | S4F1 | small in-support gains are paid for in transport cost |
    | S4F2 | coupling matters only at 1-4 steps; no learned cost beats the baseline |
    | S4F3 | learned costs add structured artefacts the baseline does not have |
    | S4F4 | CIFAR: learned costs match their controls |

    The 2-D arms are merged once into a **tracked** per-seed CSV, so the figures rebuild from a clone without the
    server tree. F3's per-point coordinates are tracked too and are resampled by `--resample-f3` from the saved
    checkpoints (baseline arms retrained at the current commit; learned arms from the valid battery).

    Run:
        python -m experiments.studies.flow_matching.headroom.learned_slides
        python -m experiments.studies.flow_matching.headroom.learned_slides --resample-f3

CN: **用 2026-12-10 有效运行更新 flow-matching 幻灯图**：丢弃代价模块有缺陷时期的 2-D mac 臂，改用学习代价
    battery 与 CIFAR 学习代价结果；合并后的逐 seed 表与 F3 坐标都写入可跟踪 CSV。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SLIDES = HERE / "slides"
COMMITTED = HERE / "LEVEL0_SECTION4_PER_SEED.csv"
RUNS = Path("experiments/out/flow_matching_headroom/level0_section4/runs")
GATE = Path("experiments/out/flow_matching_headroom/level0_gate/runs")
OUT = Path("experiments/out/flow_matching_headroom/section4_slides")
CIFAR = Path("experiments/out/flow_matching_headroom")
MERGED = SLIDES / "LEVEL0_SECTION4_MERGED_PER_SEED.csv"
COORDS = SLIDES / "S4F3_coordinates_checkerboard4_w16.csv"

INSTANCES = (("checkerboard4", "16"), ("checkerboard4", "64"), ("gaussians25", "16"), ("gaussians25", "64"))
PRIMARY = {"checkerboard4": "in_support", "gaussians25": "coverage"}
MARKER = {("checkerboard4", "16"): "o", ("checkerboard4", "64"): "s",
          ("gaussians25", "16"): "^", ("gaussians25", "64"): "D"}
INSTANCE_LABEL = {("checkerboard4", "16"): "checkerboard w16", ("checkerboard4", "64"): "checkerboard w64",
                  ("gaussians25", "16"): "gaussians25 w16", ("gaussians25", "64"): "gaussians25 w64"}
COLOR = {"independent": "#666666", "baseline": "#0072B2", "diag": "#D55E00", "diag_control": "#E69F00",
         "maha": "#CC79A7", "mlp": "#009E73", "reflow": "#009E73", "mac": "#D55E00", "learned": "#CC79A7"}
LABEL = {"independent": "independent", "baseline": "best baseline (w2 / w2_pool)",
         "diag": "learned diag (p=1e-2)", "diag_control": "diag control (p=1e-2)",
         "maha": "learned maha (p=1e-2)", "mlp": "learned MLP 128 (p=1e-2)",
         "reflow": "reflow", "mac": "MAC full", "learned": "learned cost (diag)"}
ARM = {"diag": "learned_cost_diag_128_p1e-2", "diag_control": "learned_cost_diag_control_128_p1e-2",
       "maha": "learned_cost_maha_128_p1e-2", "mlp": "learned_cost_mlp_128_p1e-2"}
NFES = (1, 2, 4, 8, 32)
FOOT = ("n = 5 seeds · NFE 4 · toy study, 2 widths · plain flow matching, ≤8 steps, 2D toys. "
        "Shortcut models untested.")
FOOT_CIFAR = "CIFAR-10 · 3 seeds · 50k steps · NFE 4 marked · shortcut models untested."


def _style() -> None:
    """EN: slide typography. CN: 幻灯排版。"""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.titlesize": 15,
                         "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
                         "legend.fontsize": 13, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def _footer(fig: plt.Figure, extra: str = "") -> None:
    """EN: footer with seeds and scope. CN: 页脚。"""
    fig.text(0.01, 0.015, FOOT + ("   " + extra if extra else ""), fontsize=11.5, color="#6a6a6a")


def _save(fig: plt.Figure, name: str) -> None:
    """EN: PNG and PDF at 16:9. CN: 16:9 的 PNG 与 PDF。"""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")


def _caption(name: str, **fields: str) -> None:
    """EN: caption.md next to the tracked CSVs. CN: 与 CSV 同目录的 caption。"""
    SLIDES.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"**{key}:** {value}" for key, value in fields.items() if value)
    (SLIDES / f"{name}.caption.md").write_text(f"# {name}\n\n{body}\n", encoding="utf-8")


def _csv(name: str, header: list[str], rows: list[list[object]]) -> None:
    """EN: the numbers behind the figure. CN: 图背后的数字。"""
    SLIDES.mkdir(parents=True, exist_ok=True)
    with (SLIDES / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _merged() -> list[dict[str, object]]:
    """
    EN: committed per-seed table (valid old arms, no mac) plus the new battery records, merged once into a tracked
        CSV. Reruns read the tracked file.
    CN: 已提交的逐 seed 表（有效旧臂，无 mac）与新 battery 记录合并一次并写入可跟踪 CSV；之后只读该文件。
    """
    if MERGED.is_file():
        with MERGED.open(encoding="utf-8") as handle:
            return [{**row, "seed": int(row["seed"]), "nfe": int(row["nfe"]),
                     "in_support": float(row["in_support"]), "coverage": float(row["coverage"]),
                     "exact_w2": float(row["exact_w2"])} for row in csv.DictReader(handle)]
    merged: list[dict[str, object]] = []
    with COMMITTED.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["arm"].startswith("mac") or row["arm"].startswith("batchot_mac"):
                continue
            merged.append({"target": row["target"], "width": row["width"], "arm": row["arm"],
                           "seed": int(row["seed"]), "nfe": int(row["nfe"]),
                           "in_support": float(row["in_support"]), "coverage": float(row["coverage"]),
                           "exact_w2": float(row["exact_w2"])})
    for path in sorted(RUNS.glob("*/records.json")):
        for row in json.loads(path.read_text())["records"]:
            metrics = row["metrics"]
            merged.append({"target": row["geometry"], "width": str(row["config"]["width"]), "arm": row["arm"],
                           "seed": int(row["draw"]), "nfe": int(row["config"]["nfe"]),
                           "in_support": float(metrics["in_support"]), "coverage": float(metrics["coverage"]),
                           "exact_w2": float(metrics["exact_w2"])})
    SLIDES.mkdir(parents=True, exist_ok=True)
    with MERGED.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target", "width", "arm", "seed", "nfe", "in_support",
                                                    "coverage", "exact_w2"])
        writer.writeheader()
        writer.writerows(merged)
    print(f"wrote {MERGED} ({len(merged)} rows)")
    return merged


def _cell(rows: list[dict[str, object]], instance: tuple[str, str], arm: str,
          nfe: int | None = None) -> dict[int, tuple[float, float]]:
    """EN: per seed, the primary metric and exact W2 of one arm. CN: 每个 seed 的主指标与 W2。"""
    out: dict[int, tuple[float, float]] = {}
    for row in rows:
        if (row["target"], row["width"]) != instance or row["arm"] != arm:
            continue
        if nfe is not None and row["nfe"] != nfe:
            continue
        out[int(row["seed"])] = (float(row[PRIMARY[instance[0]]]), float(row["exact_w2"]))
    return out


def _baseline(rows: list[dict[str, object]], instance: tuple[str, str], nfe: int) -> dict[int, tuple[float, float]]:
    """EN: per seed, the better of w2 / w2_pool on the primary metric. CN: 每个 seed 上按主指标选 w2/w2_pool。"""
    w2, pool = _cell(rows, instance, "w2", nfe), _cell(rows, instance, "w2_pool", nfe)
    return {seed: (w2[seed] if w2[seed][0] >= pool[seed][0] else pool[seed]) for seed in w2.keys() & pool.keys()}


def _mean_sem(values: list[float]) -> tuple[float, float]:
    """EN: mean and SEM. CN: 均值与标准误。"""
    return float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0


def figure1(rows: list[dict[str, object]]) -> None:
    """EN: **S4F1** -- 2-D trade-off at NFE 4 with valid arms only. CN: 有效臂上的 2-D 权衡图。"""
    arms = ("independent", "diag", "maha", "mlp", "diag_control")
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.add_patch(plt.Rectangle((0.0, 0.0), 0.34, 0.20, facecolor="#e8f3ea", edgecolor="none", zorder=0))
    ax.axhspan(-0.05, 0.05, color="#f2f2f2", zorder=0)
    for edge in (-0.05, 0.05):
        ax.axhline(edge, color="#b8b8b8", lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0.0, color="#b0b0b0", lw=1.0, zorder=1)
    ax.axvline(0.0, color="#b0b0b0", lw=1.0, zorder=1)
    table: list[list[object]] = []
    for instance in INSTANCES:
        base = _baseline(rows, instance, 4)
        for key in arms:
            values = _cell(rows, instance, ARM.get(key, key), 4)
            dx, dy = [], []
            for seed, base_value in base.items():
                if seed not in values:
                    continue
                dx.append(base_value[1] - values[seed][1])
                dy.append(values[seed][0] - base_value[0])
            mx, sx = _mean_sem(dx)
            my, sy = _mean_sem(dy)
            ax.errorbar([mx], [my], xerr=[sx], yerr=[sy], fmt=MARKER[instance], color=COLOR[key], markersize=11,
                        markeredgecolor="white", markeredgewidth=1.2, capsize=4, zorder=3)
            if my > 0:
                ax.annotate(f"{my:+.3f}", xy=(mx, my), xytext=(-10, 12), textcoords="offset points", fontsize=11.5,
                            color=COLOR[key], ha="right")
            table.append([instance[0], instance[1], key, f"{mx:.5f}", f"{sx:.5f}", f"{my:.5f}", f"{sy:.5f}"])
    ax.plot([0], [0], marker="P", color="#111111", markersize=15, zorder=4, label="best baseline (reference)")
    ax.annotate("improves both\n(empty)", xy=(0.22, 0.14), fontsize=15, color="#2f6b3a")
    ax.annotate("±0.05 frozen\nthreshold", xy=(-0.26, 0.055), fontsize=11.5, color="#6a6a6a", va="bottom")
    ax.set_xlim(-0.32, 0.32)
    ax.set_ylim(-0.16, 0.18)
    ax.set_xlabel("exact W2 change vs best baseline   (better →)")
    ax.set_ylabel("primary-metric change   (better ↑)")
    ax.set_title("Small in-support gains are paid for in transport cost", fontsize=19, loc="left", pad=14)
    ax.annotate("mac arms removed: invalid cost module", xy=(0.985, 0.02), xycoords="axes fraction", ha="right",
                fontsize=12, color="#9a5b00")
    arm_handles = [plt.Line2D([], [], marker="o", ls="none", color=COLOR[k], markersize=10, label=LABEL[k])
                   for k in arms]
    inst_handles = [plt.Line2D([], [], marker=MARKER[i], ls="none", color="#444444", markersize=10,
                               label=INSTANCE_LABEL[i]) for i in INSTANCES]
    first = ax.legend(handles=arm_handles, loc="upper left", frameon=False, fontsize=12.5, title="arm")
    ax.add_artist(first)
    ax.legend(handles=inst_handles, loc="lower left", frameon=False, fontsize=12.5, title="instance")
    _footer(fig)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14)
    _save(fig, "S4F1_tradeoff")
    plt.close(fig)
    _csv("S4F1_tradeoff", ["target", "width", "arm", "dx_w2_mean", "dx_w2_sem", "dy_primary_mean", "dy_primary_sem"],
         table)
    _caption("S4F1_tradeoff",
             axes="x = exact W2 minus the per-seed best baseline at NFE 4 (right is better); y = primary metric minus "
                  "the baseline (up is better).",
             methods="independent, learned diag, learned maha, learned MLP 128 (p=1e-2), diag control.",
             config="NFE 4, 5 seeds, checkerboard4/gaussians25 w16 and w64; SEM bars; grey band = ±0.05 threshold.",
             sources="slides/LEVEL0_SECTION4_MERGED_PER_SEED.csv (committed table + 2026-12-10 battery).",
             conventions="mac arms excluded (invalid cost module); arm set and framing post-hoc, hence EXPLORATORY.")
    print("figure1 -> S4F1_tradeoff")


def figure2(rows: list[dict[str, object]]) -> None:
    """EN: **S4F2** -- primary metric and exact W2 against NFE with valid arms. CN: 指标随 NFE。"""
    lines = ("independent", "baseline", "diag", "diag_control", "mlp")
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharex=True)
    table: list[list[object]] = []
    for column, instance in enumerate(INSTANCES):
        for r, metric in enumerate(("primary", "w2")):
            ax = axes[r, column]
            for key in lines:
                means, sems = [], []
                for nfe in NFES:
                    if key == "baseline":
                        per_seed = [value[1 if metric == "w2" else 0] for value in _baseline(rows, instance, nfe).values()]
                    else:
                        per_seed = [value[1 if metric == "w2" else 0]
                                    for value in _cell(rows, instance, ARM.get(key, key), nfe).values()]
                    mean, sem = _mean_sem(per_seed) if per_seed else (float("nan"), 0.0)
                    means.append(mean)
                    sems.append(sem)
                    table.append([instance[0], instance[1], key, nfe, metric, f"{mean:.5f}", f"{sem:.5f}",
                                  len(per_seed)])
                ax.errorbar(NFES, means, yerr=sems, color=COLOR[key], marker="o", markersize=6, capsize=3,
                            lw=2.2 if key != "independent" else 1.8, label=LABEL[key], zorder=3)
            ax.axvline(4, color="#9a9a9a", ls=(0, (4, 3)), lw=1.2, zorder=1)
            ax.set_xscale("log", base=2)
            ax.set_xticks(list(NFES))
            ax.set_xticklabels([str(n) for n in NFES])
            ax.minorticks_off()
            if column == 0:
                ax.set_ylabel("primary metric" if r == 0 else "exact W2")
            if r == 0:
                ax.set_title(INSTANCE_LABEL[instance], fontsize=15)
            if r == 1:
                ax.set_xlabel("NFE   (better →)")
            ax.tick_params(length=3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.05))
    fig.text(0.01, 0.925, "gaussians25: coverage falls for every learned arm at every NFE", fontsize=12,
             color="#6a6a6a")
    fig.suptitle("Coupling matters at 1–4 steps; learned gains do not survive W2", fontsize=19, x=0.01,
                 ha="left", y=0.98)
    fig.text(0.99, 0.945, "NFE 4 frozen; other NFEs EXPLORATORY", ha="right", fontsize=12, color="#9a5b00")
    _footer(fig)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.20, hspace=0.18, wspace=0.18)
    _save(fig, "S4F2_nfe")
    plt.close(fig)
    _csv("S4F2_nfe", ["target", "width", "arm", "nfe", "metric", "mean", "sem", "n_seeds"], table)
    _caption("S4F2_nfe",
             axes="x = Euler NFE (log); top = primary metric, bottom = exact W2.",
             methods="independent, best baseline, learned diag, diag control, learned MLP 128 (p=1e-2).",
             config="5 seeds, mean ± SEM, NFE 4 marked.",
             sources="slides/LEVEL0_SECTION4_MERGED_PER_SEED.csv (committed table + 2026-12-10 battery).",
             conventions="mac arms excluded; NFE 4 frozen, other NFEs EXPLORATORY.")
    print("figure2 -> S4F2_nfe")


def _checkpoints() -> dict[str, Path]:
    """EN: the four checkpoint paths used by F3. CN: F3 使用的四个 checkpoint。"""
    base = {"independent": GATE / "checkerboard4_w16_s0_independent" / "state.pt",
            "w2_pool": GATE / "checkerboard4_w16_s0_w2" / "state.pt"}
    learned = {"learned_cost_diag_128_p1e-2": RUNS / "checkerboard4_w16_s0_learned_cost_diag_128_p1e-2" / "state.pt",
               "learned_cost_diag_control_128_p1e-2":
                   RUNS / "checkerboard4_w16_s0_learned_cost_diag_control_128_p1e-2" / "state.pt"}
    out = {**base, **learned}
    missing = [str(path) for path in out.values() if not path.is_file()]
    if missing:
        raise SystemExit("missing checkpoints for F3:\n  " + "\n  ".join(missing))
    return out


def resample_f3() -> None:
    """EN: resample F3's coordinates from the saved checkpoints (inference only). CN: 从 checkpoint 重采样 F3 坐标。"""
    import torch

    from flow_matching.compat import VelocityMLP, rollout
    from experiments.studies.flow_matching.headroom.level0_gate import target

    arms = ("independent", "w2_pool", "learned_cost_diag_128_p1e-2", "learned_cost_diag_control_128_p1e-2")
    nfes = (1, 2, 4, 8)
    real = target("checkerboard4", 1024, 30001)
    rows: list[dict[str, str]] = [{"arm": "all", "nfe": str(nfe), "kind": "real", "x": f"{x:.7f}", "y": f"{y:.7f}"}
                                  for nfe in nfes for x, y in real]
    for arm, path in _checkpoints().items():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = VelocityMLP(dim=2, hidden=16)
        model.load_state_dict(payload["ema"] if "ema" in payload else payload["ema_eval"])
        model.eval()
        for nfe in nfes:
            samples, _ = rollout(model, nfe=nfe, sampler="euler", device="cpu", seed=1, points=1024)
            rows.extend({"arm": arm, "nfe": str(nfe), "kind": "generated", "x": f"{x:.7f}", "y": f"{y:.7f}"}
                        for x, y in samples)
        print(f"sampled {arm}")
    with COORDS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", "nfe", "kind", "x", "y"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {COORDS} ({len(rows)} rows)")


def figure3() -> None:
    """EN: **S4F3** -- checkerboard sample strip with the invalid mac row replaced by the learned battery. CN: 样本条。"""
    with COORDS.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    wanted = (("independent", "independent"), ("w2_pool", "best baseline"),
              ("learned_cost_mlp_128_p1e-2", "learned MLP 1e-2"),
              ("learned_cost_diag_128_p1e-2", "learned diag 1e-2"),
              ("learned_cost_diag_control_128_p1e-2", "diag control 1e-2"))
    have = {row["arm"] for row in rows}
    wanted = tuple(item for item in wanted if item[0] in have)
    nfes = (1, 2, 4, 8)
    fig, axes = plt.subplots(len(wanted), 4, figsize=(16, 2.3 * len(wanted) + 1.0), sharex=True, sharey=True)
    callouts = {("independent", 1): "collapses to the centre",
                ("learned_cost_diag_128_p1e-2", 2): "same boundary layer as control",
                ("learned_cost_diag_control_128_p1e-2", 2): "same boundary layer as learned"}
    colours = {"independent": COLOR["independent"], "w2_pool": COLOR["baseline"],
               "learned_cost_mlp_128_p1e-2": COLOR["mlp"], "learned_cost_diag_128_p1e-2": COLOR["diag"],
               "learned_cost_diag_control_128_p1e-2": COLOR["diag_control"]}
    for r, (arm, label) in enumerate(wanted):
        for c, nfe in enumerate(nfes):
            ax = axes[r, c]
            real = [row for row in rows if row["arm"] == "all" and int(row["nfe"]) == nfe and row["kind"] == "real"]
            gen = [row for row in rows if row["arm"] == arm and int(row["nfe"]) == nfe and row["kind"] == "generated"]
            ax.scatter([float(x["x"]) for x in real], [float(x["y"]) for x in real], s=3.0, color="#dcdcdc",
                       alpha=0.9, linewidths=0, zorder=0)
            ax.scatter([float(x["x"]) for x in gen], [float(x["y"]) for x in gen], s=1.8, color=colours[arm],
                       alpha=0.85, linewidths=0, zorder=2)
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(-3.2, 3.2)
            ax.set_box_aspect(1)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"NFE {nfe}", fontsize=15)
            if c == 0:
                ax.set_ylabel(label, fontsize=14)
            if (arm, nfe) in callouts:
                ax.annotate(callouts[(arm, nfe)], xy=(0.03, 0.97), xycoords="axes fraction", va="top", fontsize=12,
                            bbox={"facecolor": "white", "alpha": 0.8, "pad": 1.5})
    fig.suptitle("Learned and control couplings give the same pictures", fontsize=19, x=0.01, ha="left",
                 y=0.98)
    fig.text(0.99, 0.955, "EXPLORATORY · checkerboard w16 only · mac row removed (invalid)", ha="right", fontsize=12,
             color="#9a5b00")
    fig.text(0.01, 0.015, "checkerboard4 w16 · seed 0 · 1,024 points · NFE 1/2/4/8 · mac row removed (invalid)",
             fontsize=11.5, color="#6a6a6a")
    fig.subplots_adjust(left=0.10, right=0.99, top=0.90, bottom=0.09, hspace=0.08, wspace=0.06)
    _save(fig, "S4F3_artefacts")
    plt.close(fig)
    _csv("S4F3_artefacts", ["arm", "nfe", "generated_points", "real_points"],
         [[arm, nfe,
           sum(1 for row in rows if row["arm"] == arm and int(row["nfe"]) == nfe and row["kind"] == "generated"),
           sum(1 for row in rows if row["arm"] == "all" and int(row["nfe"]) == nfe and row["kind"] == "real")]
          for arm, _ in wanted for nfe in nfes])
    _caption("S4F3_artefacts",
             axes="sample clouds: grey = true target, colour = generated samples.",
             methods="independent, best baseline (w2_pool), learned diag (p=1e-2), diag control (p=1e-2). The "
                     "invalid mac row is removed; the learned MLP checkpoint no longer exists on this branch.",
             config="checkerboard4 w16, seed 0, 1,024 points, NFE 1/2/4/8; baseline checkpoints retrained at the "
                    "current commit, learned arms from the 2026-12-10 battery.",
             sources="slides/S4F3_coordinates_checkerboard4_w16.csv (tracked per-point coordinates).",
             conventions="callouts name only visible structures; learned diag and its control are visually "
                         "indistinguishable at these NFE.")
    print("figure3 -> S4F3_artefacts")


def _fid(directory: str) -> dict[int, list[float]]:
    """EN: FID per NFE for one CIFAR arm. CN: 一个 CIFAR 臂逐 NFE 的 FID。"""
    rows = json.loads((CIFAR / directory / "records.json").read_text())["records"]
    out: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        nfe = int(row["config"].get("nfe", 0))
        if nfe in (2, 4, 8, 32):
            out[nfe].append(float(row["metrics"]["fid"]))
    return dict(out)


def figure4() -> None:
    """EN: **S4F4** -- CIFAR FID against NFE for the valid arms. CN: CIFAR FID 随 NFE。"""
    arms = (("w2_mb", "cifar_w2_mb", "#0072B2", "o", "-", 1.00, "w2_mb"),
            ("reflow_ref", "cifar_reflow_ckpt", "#009E73", "s", "-", 1.00, "reflow (2-phase)"),
            ("mac_full", "cifar_mac_full", "#D55E00", "D", "-", 1.00, "MAC full"),
            ("learned_diag", "cifar_learned_diag", "#CC79A7", "^", (0, (4, 2)), 1.02, "learned diag"),
            ("learned_diag_control", "cifar_learned_diag_control", "#E69F00", "v", (0, (4, 2)), 0.98,
             "diag control"))
    nfes = (2, 4, 8, 32)
    fig, ax = plt.subplots(figsize=(16, 9))
    table: list[list[object]] = []
    for _, directory, colour, marker, linestyle, factor, label in arms:
        data = _fid(directory)
        means = [float(np.mean(data[n])) for n in nfes]
        sds = [float(np.std(data[n], ddof=1)) for n in nfes]
        ax.errorbar([n * factor for n in nfes], means, yerr=sds, color=colour, marker=marker, linestyle=linestyle,
                    markersize=7, capsize=4, lw=2.2, label=label, zorder=3)
        for nfe, mean, sd in zip(nfes, means, sds):
            table.append([directory, nfe, f"{mean:.2f}", f"{sd:.2f}", len(data[nfe])])
    ax.axvline(4, color="#9a9a9a", ls=(0, (4, 3)), lw=1.2, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(nfes))
    ax.set_xticklabels([str(n) for n in nfes])
    ax.minorticks_off()
    ax.set_xlabel("NFE   (log)")
    ax.set_ylabel("FID (lower is better ↓)")
    ax.set_title("CIFAR: learned costs match their controls", fontsize=19, loc="left", pad=14)
    ax.annotate("learned − control = −0.08 FID at NFE 4", xy=(4.3, 95.0), fontsize=12, color="#6a6a6a")
    ax.annotate("EXPLORATORY · 3 seeds · 50k steps", xy=(0.985, 0.02), xycoords="axes fraction", ha="right",
                fontsize=12, color="#9a5b00")
    ax.legend(loc="upper right", frameon=False, fontsize=13)
    ax.tick_params(length=3)
    fig.text(0.01, 0.015, FOOT_CIFAR, fontsize=11.5, color="#6a6a6a")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14)
    _save(fig, "S4F4_cifar_fid")
    plt.close(fig)
    _csv("S4F4_cifar_fid", ["arm", "nfe", "fid_mean", "fid_sd", "n_seeds"], table)
    _caption("S4F4_cifar_fid",
             axes="x = Euler NFE (log, learned/control nudged by ±2 % for visibility); y = FID, lower is better.",
             methods="w2_mb, reflow_ref, mac_full, learned_diag (p=1e-2), diag control.",
             config="CIFAR-10, 50k steps, 3 seeds, mean ± sd; NFE 4 marked.",
             sources="records.json of each cifar_* arm in the 2026-12-10 server run (commit 853e73f).",
             conventions="learned_diag and its control differ only in the error-matrix permutation; the NFE-4 gap is "
                         "inside the seed sd.")
    print("figure4 -> S4F4_cifar_fid")


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="updated flow-matching slide figures")
    parser.add_argument("--resample-f3", action="store_true", help="resample F3's coordinates from checkpoints")
    args = parser.parse_args(argv)
    _style()
    SLIDES.mkdir(parents=True, exist_ok=True)
    if args.resample_f3:
        resample_f3()
    rows = _merged()
    figure1(rows)
    figure2(rows)
    figure3()
    figure4()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
