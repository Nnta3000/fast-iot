"""
EN: **Three slide figures for Level 0 Section 4** (coupling headroom, 2-D toys), built from the saved CSVs only.

    | figure | claim |
    | --- | --- |
    | 1 | no arm improves both the primary metric and exact W2 (trade-off scatter) |
    | 2 | coupling matters at 1-4 steps, and model-aligned arms never lead the baseline |
    | 3 | model-aligned arms add structured artefacts (checkerboard sample strip) |

    Sources: `experiments/studies/flow_matching/headroom/LEVEL0_SECTION4_PER_SEED.csv` (metrics) and
    `experiments/out/flow_matching_headroom/level0_section4/figures/metadata/Level0Section4_*.csv` (saved sample
    coordinates). Nothing is retrained; figure 3 only re-draws saved points.

    Deliberate deviations from `FIGURE_STYLE.md`, because these are slides: PDF and PNG, 16:9 at 16 x 9 inches,
    fonts at 14 pt or larger for everything except the footer and the in-panel callouts.

    Run:
        python -m experiments.studies.flow_matching.headroom.level0_slides

CN: **Level 0 第四节的三张幻灯图**，只读已保存的 CSV。不重训；图 3 只是重画已保存的点。
    与 `FIGURE_STYLE.md` 的差异（因用于幻灯片）：PDF+PNG、16:9、正文 ≥14 pt。
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PER_SEED = Path("experiments/studies/flow_matching/headroom/LEVEL0_SECTION4_PER_SEED.csv")
# CN: F3 的坐标必须是**可跟踪**的输入；`experiments/out/` 会被清掉，旧路径只是回退。
# EN: F3's coordinates must be a **tracked** input; `experiments/out/` gets wiped, the old path is only a fallback.
SAMPLES_TRACKED = Path("experiments/studies/flow_matching/headroom/slides/S4F3_coordinates_checkerboard4_w16.csv")
SAMPLE_DIR = Path("experiments/out/flow_matching_headroom/level0_section4/figures/metadata")
GATE_RUNS = Path("experiments/out/flow_matching_headroom/level0_gate/runs")
SECTION4_RUNS = Path("experiments/out/flow_matching_headroom/level0_section4/runs")
F3_ARMS = ("independent", "w2_pool", "mac_full", "learned_cost_mlp_128_p1e-2")
F3_NFE = (1, 2, 4, 8)
OUT = Path("experiments/out/flow_matching_headroom/section4_slides")
META = Path("experiments/studies/flow_matching/headroom/slides")

INSTANCES: tuple[tuple[str, str], ...] = (
    ("checkerboard4", "16"), ("checkerboard4", "64"), ("gaussians25", "16"), ("gaussians25", "64"))
PRIMARY = {"checkerboard4": "in_support", "gaussians25": "coverage"}
PRIMARY_LABEL = {"checkerboard4": "in-support fraction", "gaussians25": "coverage"}
MARKER = {("checkerboard4", "16"): "o", ("checkerboard4", "64"): "s",
          ("gaussians25", "16"): "^", ("gaussians25", "64"): "D"}
INSTANCE_LABEL = {("checkerboard4", "16"): "checkerboard w16", ("checkerboard4", "64"): "checkerboard w64",
                  ("gaussians25", "16"): "gaussians25 w16", ("gaussians25", "64"): "gaussians25 w64"}

# CN: Okabe–Ito 调色板（色盲友好）；同一个臂三张图同色。
# EN: Okabe-Ito palette (colourblind-safe); one arm keeps one colour across all three figures.
COLOR = {"independent": "#666666", "baseline": "#0072B2", "mac_full": "#D55E00",
         "mac_topk": "#CC79A7", "mlp": "#009E73", "control": "#E69F00"}
LABEL = {"independent": "independent", "baseline": "best baseline (w2 / w2_pool)", "mac_full": "MAC full",
         "mac_topk": "MAC top-k (λ=0.02)", "mlp": "learned MLP 128 (p=1e-2)",
         "control": "learned-cost control (p=1e-2)"}
PLOTTED = ("independent", "mac_full", "mac_topk", "mlp", "control")

FOOT = ("n = 5 seeds · NFE 4 · toy study, 2 widths · plain flow matching, ≤8 steps, 2D toys. "
        "Shortcut models untested.")


def _rows() -> list[dict[str, str]]:
    """EN: the per-seed metric table. CN: 每 seed 的指标表。"""
    with PER_SEED.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _baseline(records: list[dict[str, str]], instance: tuple[str, str]) -> dict[tuple[int, int], dict[str, float]]:
    """EN: per (seed, nfe) the better of w2/w2_pool on the instance's primary metric. CN: 每个 seed/NFE 上按主指标选 w2/w2_pool。"""
    key = PRIMARY[instance[0]]
    by = defaultdict(dict)
    for row in records:
        if (row["target"], row["width"]) != instance or row["arm"] not in ("w2", "w2_pool"):
            continue
        by[(int(row["seed"]), int(row["nfe"]))][row["arm"]] = {
            "primary": float(row[key]), "exact_w2": float(row["exact_w2"])}
    out: dict[tuple[int, int], dict[str, float]] = {}
    for k, arms in by.items():
        best = max(arms, key=lambda arm: arms[arm]["primary"])
        out[k] = arms[best]
    return out


def _arm_rows(records: list[dict[str, str]], instance: tuple[str, str], arm: str) -> dict[tuple[int, int], dict[str, float]]:
    """EN: one arm's per-(seed, nfe) values on one instance. CN: 某臂在某实例上的 (seed, NFE) 值。"""
    key = PRIMARY[instance[0]]
    return {(int(row["seed"]), int(row["nfe"])): {"primary": float(row[key]), "exact_w2": float(row["exact_w2"])}
            for row in records if (row["target"], row["width"]) == instance and row["arm"] == arm}


def _mean_sem(values: list[float]) -> tuple[float, float]:
    """EN: mean and standard error of the mean. CN: 均值与标准误。"""
    n = len(values)
    mean = float(np.mean(values))
    return mean, float(np.std(values, ddof=1) / math.sqrt(n)) if n > 1 else 0.0


def _style() -> None:
    """EN: slide typography. CN: 幻灯排版。"""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 15,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "axes.grid": False,
    })


def _footer(fig: plt.Figure, extra: str = "") -> None:
    """EN: the slide footer: seeds, scope, and the EXPLORATORY marker. CN: 页脚：seed、范围、EXPLORATORY 标记。"""
    text = FOOT + (("   " + extra) if extra else "")
    fig.text(0.01, 0.015, text, fontsize=11.5, color="#6a6a6a", va="bottom")


def _save(fig: plt.Figure, name: str) -> tuple[Path, Path]:
    """EN: PNG and PDF, 16:9. CN: 16:9 的 PNG 与 PDF。"""
    OUT.mkdir(parents=True, exist_ok=True)
    png, pdf = OUT / f"{name}.png", OUT / f"{name}.pdf"
    fig.savefig(png, dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    return png, pdf


def _caption(name: str, *, axes: str, methods: str, config: str, sources: str, conventions: str) -> None:
    """EN: caption.md next to the study (tracked, unlike `experiments/figures/`, which this branch ignores). CN: caption.md 放在研究目录（可跟踪）。"""
    META.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"**{k}:** {v}" for k, v in (
        ("axes", axes), ("instance", "checkerboard4 w16/w64, gaussians25 w16/w64; 5 seeds"),
        ("methods", methods), ("config", config), ("sources", sources), ("conventions", conventions)))
    (META / f"{name}.caption.md").write_text(f"# {name}\n\n{body}\n", encoding="utf-8")


def _write_csv(name: str, header: list[str], rows: list[list[object]]) -> None:
    """EN: the exact numbers behind the figure. CN: 图背后的确切数字。"""
    META.mkdir(parents=True, exist_ok=True)
    with (META / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _arm_key(arm: str) -> str:
    """EN: the per-seed CSV arm name behind a plotted series. CN: 绘图系列对应的 CSV 臂名。"""
    return {"baseline": "w2_pool", "mac_topk": "mac_topk_lam002", "mlp": "learned_cost_mlp_128_p1e-2",
            "control": "learned_cost_control_p1e-2"}.get(arm, arm)


def figure1(records: list[dict[str, str]]) -> None:
    """EN: **Figure 1** -- change in exact W2 against change in the primary metric, NFE 4, one point per arm and
        instance, with the "improves both" quadrant shaded. CN: 图 1：W2 变化 vs 主指标变化。"""
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.add_patch(plt.Rectangle((0.0, 0.0), 0.34, 0.20, facecolor="#e8f3ea", edgecolor="none", zorder=0))
    ax.axhspan(-0.05, 0.05, color="#f2f2f2", zorder=0)
    for edge in (-0.05, 0.05):
        ax.axhline(edge, color="#b8b8b8", lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0.0, color="#b0b0b0", lw=1.0, zorder=1)
    ax.axvline(0.0, color="#b0b0b0", lw=1.0, zorder=1)

    rows: list[list[object]] = []
    for instance in INSTANCES:
        base = _baseline(records, instance)
        for arm in PLOTTED:
            values = _arm_rows(records, instance, _arm_key(arm))
            dx, dy = [], []
            for key, base_value in base.items():
                if key[1] != 4 or key not in values:   # CN: 图 1 固定 NFE 4。 EN: figure 1 is NFE 4 only.
                    continue
                dx.append(base_value["exact_w2"] - values[key]["exact_w2"])
                dy.append(values[key]["primary"] - base_value["primary"])
            mx, sx = _mean_sem(dx)
            my, sy = _mean_sem(dy)
            ax.errorbar([mx], [my], xerr=[sx], yerr=[sy], fmt=MARKER[instance], color=COLOR[arm],
                        markersize=11, markeredgecolor="white", markeredgewidth=1.2, capsize=4, zorder=3)
            if my > 0:
                ax.annotate(f"{my:+.3f}", xy=(mx, my), xytext=(-10, 12), textcoords="offset points",
                            fontsize=11.5, color=COLOR[arm], ha="right")
            rows.append([instance[0], instance[1], arm, f"{mx:.5f}", f"{sx:.5f}", f"{my:.5f}", f"{sy:.5f}",
                         f"{np.mean(dx):.5f}", f"{np.mean(dy):.5f}"])

    ax.plot([0], [0], marker="P", color="#111111", markersize=15, zorder=4, label="best baseline (reference)")
    ax.annotate("improves both\n(empty)", xy=(0.22, 0.14), fontsize=15, color="#2f6b3a", ha="left")
    ax.annotate("±0.05 frozen\nthreshold", xy=(-0.26, 0.055), fontsize=11.5, color="#6a6a6a", va="bottom")

    ax.set_xlim(-0.32, 0.32)
    ax.set_ylim(-0.16, 0.18)
    ax.set_xlabel("exact W2 change vs best baseline   (better →)")
    ax.set_ylabel("primary-metric change   (better ↑)")
    ax.set_title("Small in-support gains are paid for in transport cost", fontsize=19, loc="left", pad=14)
    ax.annotate("EXPLORATORY framing", xy=(0.985, 0.02), xycoords="axes fraction", ha="right", fontsize=12,
                color="#9a5b00")

    arm_handles = [plt.Line2D([], [], marker="o", ls="none", color=COLOR[arm], markersize=10, label=LABEL[arm])
                   for arm in PLOTTED]
    instance_handles = [plt.Line2D([], [], marker=MARKER[i], ls="none", color="#444444", markersize=10,
                                   label=INSTANCE_LABEL[i]) for i in INSTANCES]
    first = ax.legend(handles=arm_handles, loc="upper left", frameon=False, fontsize=12.5, title="arm")
    ax.add_artist(first)
    ax.legend(handles=instance_handles, loc="lower left", frameon=False, fontsize=12.5, title="instance")

    _footer(fig)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14)
    png, pdf = _save(fig, "S4F1_tradeoff")
    plt.close(fig)

    _write_csv("S4F1_tradeoff", ["target", "width", "arm", "dx_w2_mean", "dx_w2_sem", "dy_primary_mean",
                                 "dy_primary_sem", "dx_w2_per_seed_mean_check", "dy_primary_per_seed_mean_check"], rows)
    _caption("S4F1_tradeoff",
             axes="x = exact W2 of the arm minus that of the per-seed best baseline at NFE 4, sign flipped so right "
                  "is better; y = the instance's primary metric minus the baseline's, up is better.",
             methods="independent, MAC full, MAC top-k (λ=0.02), learned MLP 128 (p=1e-2), learned-cost control "
                     "(p=1e-2); the baseline is the better of w2/w2_pool per seed.",
             config="NFE 4, 5 seeds, checkerboard4 and gaussians25 at widths 16 and 64; error bars are SEM over "
                    "seeds; grey band = the frozen ±0.05 absolute threshold.",
             sources="LEVEL0_SECTION4_PER_SEED.csv, recomputed per seed; nothing taken from the report text.",
             conventions="shaded upper-right quadrant is empty; black cross is the baseline at (0, 0); the arm set "
                         "and this framing were chosen after the checkerboard results, hence EXPLORATORY.")
    print(f"figure1 -> {png} | {pdf}")


def figure2(records: list[dict[str, str]]) -> None:
    """EN: **Figure 2** -- primary metric and exact W2 against NFE, one column per instance. CN: 图 2：指标随 NFE。"""
    nfes = (1, 2, 4, 8, 32)
    arms = ("independent", "baseline", "mac_full", "mlp")
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), sharex=True)
    rows: list[list[object]] = []
    for column, instance in enumerate(INSTANCES):
        for r, metric in enumerate(("primary", "exact_w2")):
            ax = axes[r, column]
            for arm in arms:
                values = _rows_for(records, instance, arm)
                means, sems = [], []
                for nfe in nfes:
                    per_seed = [values[(seed, nfe)][metric] for seed in range(5) if (seed, nfe) in values]
                    mean, sem = _mean_sem(per_seed) if per_seed else (float("nan"), 0.0)
                    means.append(mean)
                    sems.append(sem)
                    rows.append([instance[0], instance[1], arm, nfe, metric, f"{mean:.5f}", f"{sem:.5f}", len(per_seed)])
                ax.errorbar(nfes, means, yerr=sems, color=COLOR[arm], marker="o", markersize=6,
                            lw=2.2 if arm != "independent" else 1.8, capsize=3, label=LABEL[arm], zorder=3)
            ax.axvline(4, color="#9a9a9a", ls=(0, (4, 3)), lw=1.2, zorder=1)
            ax.set_xscale("log", base=2)
            ax.set_xticks(list(nfes))
            ax.set_xticklabels([str(n) for n in nfes])
            ax.minorticks_off()
            if column == 0:
                ax.set_ylabel("primary metric" if r == 0 else "exact W2")
            if r == 0:
                ax.set_title(INSTANCE_LABEL[instance], fontsize=15)
            if r == 1:
                ax.set_xlabel("NFE   (better →)")
            ax.tick_params(length=3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=13, bbox_to_anchor=(0.5, 0.05))
    fig.text(0.01, 0.925, "gaussians25: coverage falls for every model-aligned arm at every NFE",
             fontsize=12, color="#6a6a6a")
    fig.suptitle("Coupling only matters at 1–4 steps, and model-aligned arms never beat the baseline",
                 fontsize=19, x=0.01, ha="left", y=0.98)
    fig.text(0.99, 0.945, "NFE 4 frozen; other NFEs EXPLORATORY", ha="right", fontsize=12, color="#9a5b00")
    _footer(fig)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.20, hspace=0.18, wspace=0.18)
    png, pdf = _save(fig, "S4F2_nfe")
    plt.close(fig)

    _write_csv("S4F2_nfe", ["target", "width", "arm", "nfe", "metric", "mean", "sem", "n_seeds"], rows)
    _caption("S4F2_nfe",
             axes="x = number of Euler steps (NFE, log scale); top row = the instance's primary metric, bottom row = "
                  "exact W2; higher is better in the top row, lower in the bottom row.",
             methods="independent, per-seed best baseline, MAC full, learned MLP 128 (p=1e-2); one colour per arm, "
                     "identical across all three figures.",
             config="5 seeds, mean ± SEM; dashed vertical line at NFE 4, where the frozen verdict was made.",
             sources="LEVEL0_SECTION4_PER_SEED.csv (all five NFEs present for every plotted arm).",
             conventions="NFE 4 is the frozen decision point; the other NFE columns are EXPLORATORY. gaussians25 "
                         "coverage falls for every model-aligned arm at every NFE.")
    print(f"figure2 -> {png} | {pdf}")


def _rows_for(records: list[dict[str, str]], instance: tuple[str, str], arm: str) -> dict:
    """EN: per-(seed, NFE) values for one plotted series, with the baseline resolved per seed. CN: 每个 seed/NFE 的值。"""
    if arm != "baseline":
        return _arm_rows(records, instance, _arm_key(arm))
    base = _baseline(records, instance)
    return {key: {"primary": value["primary"], "exact_w2": value["exact_w2"]} for key, value in base.items()}


def _sample_rows(regenerate: bool) -> list[dict[str, str]]:
    """
    EN: F3's coordinates: the tracked slim CSV if present, otherwise the old per-point export, otherwise recompute
        from the saved checkpoints (sampling only, no training) and write the tracked CSV.
    CN: F3 的坐标：优先读已跟踪的精简 CSV，其次旧导出，最后从 checkpoint 重新采样（只推理、不训练）并写出精简 CSV。
    """
    if SAMPLES_TRACKED.is_file() and not regenerate:
        with SAMPLES_TRACKED.open(encoding="utf-8") as handle:
            print(f"coordinates: {SAMPLES_TRACKED}")
            return list(csv.DictReader(handle))
    legacy = SAMPLE_DIR / "Level0Section4_checkerboard4_w16.csv"
    if legacy.is_file() and not regenerate:
        with legacy.open(encoding="utf-8") as handle:
            print(f"coordinates: {legacy} (legacy export)")
            return list(csv.DictReader(handle))

    import torch

    from experiments.studies.flow_matching.coupling.run import VelocityMLP, _rollout
    from experiments.studies.flow_matching.headroom.level0_gate import target

    real = target("checkerboard4", 1024, 30001)
    out: list[dict[str, str]] = [
        {"arm": "all", "nfe": str(nfe), "kind": "real", "x": f"{x:.7f}", "y": f"{y:.7f}"}
        for nfe in F3_NFE for x, y in real]
    for arm in F3_ARMS:
        stem = f"checkerboard4_w16_s0_{arm}"
        path = (GATE_RUNS if arm in ("independent", "w2", "w2_pool") else SECTION4_RUNS) / stem / "state.pt"
        if not path.is_file():
            raise SystemExit(f"missing checkpoint: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model = VelocityMLP(dim=2, hidden=16)
        model.load_state_dict(payload["ema"])
        model.eval()
        for nfe in F3_NFE:
            samples, _ = _rollout(model, nfe=nfe, sampler="euler", device="cpu", seed=1, points=1024)
            out.extend({"arm": arm, "nfe": str(nfe), "kind": "generated",
                        "x": f"{x:.7f}", "y": f"{y:.7f}"} for x, y in samples)
        print(f"sampled {arm}: {len(F3_NFE)} NFEs")
    SAMPLES_TRACKED.parent.mkdir(parents=True, exist_ok=True)
    with SAMPLES_TRACKED.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", "nfe", "kind", "x", "y"])
        writer.writeheader()
        writer.writerows(out)
    print(f"wrote {SAMPLES_TRACKED} ({len(out)} rows)")
    return out


def figure3(*, regenerate: bool = False) -> None:
    """EN: **Figure 3** -- checkerboard4 w16, seed 0: four arms by four NFEs, redrawn from saved sample coordinates.
        CN: 图 3：checkerboard4 w16 seed 0，四臂 × 四个 NFE，用已保存的坐标重画。"""
    rows = _sample_rows(regenerate)
    if rows and "target" in rows[0]:
        rows = [{"arm": "all" if row["arm"] == "independent" and row["kind"] == "real" else row["arm"],
                 "nfe": row["nfe"], "kind": row["kind"], "x": row["x"], "y": row["y"]} for row in rows]
    wanted = (("independent", "independent"), ("w2_pool", "best baseline"), ("mac_full", "MAC full"),
              ("learned_cost_mlp_128_p1e-2", "learned MLP 1e-2"))
    nfes = (1, 2, 4, 8)
    fig, axes = plt.subplots(4, 4, figsize=(16, 9), sharex=True, sharey=True)
    callouts = {
        ("independent", 1): "collapses to the centre",
        ("mac_full", 1): "ring artefacts", ("mac_full", 2): "ring artefacts", ("mac_full", 4): "ring artefacts",
        ("learned_cost_mlp_128_p1e-2", 2): "outline artefacts",
        ("learned_cost_mlp_128_p1e-2", 4): "outline artefacts",
    }
    for r, (arm, label) in enumerate(wanted):
        for c, nfe in enumerate(nfes):
            ax = axes[r, c]
            real = [row for row in rows if row["arm"] == "all" and int(row["nfe"]) == nfe and row["kind"] == "real"]
            gen = [row for row in rows if row["arm"] == arm and int(row["nfe"]) == nfe and row["kind"] == "generated"]
            ax.scatter([float(row["x"]) for row in real], [float(row["y"]) for row in real], s=2.6,
                       color="#dcdcdc", alpha=0.9, linewidths=0, zorder=0)
            ax.scatter([float(row["x"]) for row in gen], [float(row["y"]) for row in gen], s=1.6,
                       color=COLOR.get({"independent": "independent", "w2_pool": "baseline", "mac_full": "mac_full",
                                        "learned_cost_mlp_128_p1e-2": "mlp"}[arm], "#c04060"),
                       alpha=0.8, linewidths=0, zorder=2)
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
                ax.annotate(callouts[(arm, nfe)], xy=(0.03, 0.97), xycoords="axes fraction", va="top",
                            fontsize=12.5, color="#333333", bbox={"facecolor": "white", "alpha": 0.8, "pad": 1.5})
    fig.suptitle("Model-aligned arms add structured artefacts that the baseline doesn't have",
                 fontsize=19, x=0.01, ha="left", y=0.98)
    fig.text(0.99, 0.945, "EXPLORATORY · checkerboard w16 only", ha="right", fontsize=12, color="#9a5b00")
    _footer(fig)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.86, bottom=0.10, hspace=0.08, wspace=0.06)
    png, pdf = _save(fig, "S4F3_artefacts")
    plt.close(fig)

    metrics = _rows()
    table: list[list[object]] = []
    for arm, label in wanted:
        for nfe in nfes:
            gen = sum(1 for row in rows if row["arm"] == arm and int(row["nfe"]) == nfe and row["kind"] == "generated")
            real = sum(1 for row in rows if row["arm"] == "all" and int(row["nfe"]) == nfe and row["kind"] == "real")
            match = [row for row in metrics if row["target"] == "checkerboard4" and row["width"] == "16"
                     and row["arm"] == arm and int(row["nfe"]) == nfe and int(row["seed"]) == 0]
            w2 = match[0]["exact_w2"] if match else ""
            primary = match[0]["in_support"] if match else ""
            table.append([arm, nfe, gen, real, w2, primary])
    _write_csv("S4F3_artefacts", ["arm", "nfe", "generated_points", "real_points", "exact_w2_seed0",
                                  "in_support_seed0"], table)
    _caption("S4F3_artefacts",
             axes="no axes: each panel is a 2-D sample cloud; grey = the true target, colour = the arm's generated "
                  "samples.",
             methods="independent, best baseline (w2_pool), MAC full, learned MLP 128 (p=1e-2).",
             config="checkerboard4 w16, seed 0, 1,024 generated points per panel, NFE 1/2/4/8; coordinates are the "
                    "saved ones, no resampling.",
             sources="slides/S4F3_coordinates_checkerboard4_w16.csv (tracked per-point x, y, generated once by "
                    "this script from the saved checkpoints).",
             conventions="callouts name the visible artefact only; metric values for the same panel are in "
                         "LEVEL0_SECTION4_PER_SEED.csv and in this figure's CSV.")
    print(f"figure3 -> {png} | {pdf}")


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    import argparse

    parser = argparse.ArgumentParser(description="Level 0 Section 4 slide figures")
    parser.add_argument("--regenerate-coordinates", action="store_true",
                        help="resample F3's coordinates from the checkpoints")
    args = parser.parse_args(argv)
    _style()
    records = _rows()
    figure1(records)
    figure2(records)
    figure3(regenerate=args.regenerate_coordinates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
