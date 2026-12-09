"""
EN: **Section 4 report under the amended Level 0 protocol.** Per-seed structural metrics, paired decision
    arithmetic, plan properties, and learned-cost drift/entropy. Reads `done.json` only; no training.

CN: **修订版 Level 0 Section 4 报告。** 逐 seed 结构指标、配对判据算术、计划属性、learned cost 漂移/熵。
    只读 done.json，不训练。

    python -m experiments.studies.flow_matching_headroom.level0_section4_report
"""

from __future__ import annotations

import json
import csv
import math
from pathlib import Path

import numpy as np

from experiments.studies.flow_matching_headroom.level0_metrics import PRIMARY

OUT = Path("experiments/out/flow_matching_headroom/level0_section4")
TARGETS = ("checkerboard4", "gaussians25", "pinwheel5")
WIDTHS = (16, 64)
INFORMATIVE = {("checkerboard4", 16), ("checkerboard4", 64), ("gaussians25", 16),
               ("gaussians25", 64), ("pinwheel5", 16)}
ARMS = (
    "independent", "w2", "w2_pool",
    "mac_topk_lam002", "mac_topk_lam008",
    "batchot_mac_topk_lam002", "batchot_mac_topk_lam008",
    "mac_full",
    "learned_cost_128_p1e-3", "learned_cost_128_p1e-2",
    "learned_cost_mlp_128_p1e-3", "learned_cost_mlp_128_p1e-2",
    "learned_cost_control_p1e-3", "learned_cost_control_p1e-2",
    "learned_cost_diag_128_p1e-3", "learned_cost_diag_128_p1e-2",
    "learned_cost_maha_128_p1e-3", "learned_cost_maha_128_p1e-2",
    "learned_cost_rbf_128_p1e-3", "learned_cost_rbf_128_p1e-2",
    "learned_cost_diag_control_128_p1e-3", "learned_cost_diag_control_128_p1e-2",
    "learned_cost_maha_control_128_p1e-3", "learned_cost_maha_control_128_p1e-2",
    "learned_cost_rbf_control_128_p1e-3", "learned_cost_rbf_control_128_p1e-2",
)
LEARNED = {
    "learned_cost_128_p1e-3": "learned_cost_control_p1e-3",
    "learned_cost_128_p1e-2": "learned_cost_control_p1e-2",
    "learned_cost_mlp_128_p1e-3": "learned_cost_control_p1e-3",
    "learned_cost_mlp_128_p1e-2": "learned_cost_control_p1e-2",
    "learned_cost_diag_128_p1e-3": "learned_cost_diag_control_128_p1e-3",
    "learned_cost_diag_128_p1e-2": "learned_cost_diag_control_128_p1e-2",
    "learned_cost_maha_128_p1e-3": "learned_cost_maha_control_128_p1e-3",
    "learned_cost_maha_128_p1e-2": "learned_cost_maha_control_128_p1e-2",
    "learned_cost_rbf_128_p1e-3": "learned_cost_rbf_control_128_p1e-3",
    "learned_cost_rbf_128_p1e-2": "learned_cost_rbf_control_128_p1e-2",
}


def _done() -> list[dict[str, object]]:
    """EN: all completed Section 4 runs. CN: 所有完成的 Section 4 运行。"""
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((OUT / "runs").glob("*/done.json"))]


def _key(payload: dict[str, object]) -> tuple[str, int, str, int]:
    """EN: (target,width,arm,seed). CN: 同上。"""
    config = payload["config"]
    return str(config["dataset"]), int(config["width"]), str(config["arm"]), int(config["seed"])


def _nfe4(payload: dict[str, object]) -> dict[str, float]:
    """EN: the NFE4 row. CN: NFE4 行。"""
    return next(row for row in payload["rows"] if int(row["nfe"]) == 4)  # type: ignore[index]


def _mean_sd(values: list[float]) -> str:
    """EN: mean±sd. CN: mean±sd。"""
    array = np.asarray(values, dtype=np.float64)
    return f"{array.mean():.4f}±{array.std(ddof=1):.4f}" if array.size > 1 else f"{array.mean():.4f}"


def _paired(method: list[float], baseline: list[float], threshold_fraction: float,
            relative: bool = False) -> dict[str, float]:
    """EN: paired method-baseline arithmetic; positive is better for fractions. CN: 配对差；分数越大越好。"""
    difference = np.asarray(method) - np.asarray(baseline)
    sem = float(difference.std(ddof=1) / math.sqrt(len(difference))) if len(difference) > 1 else float("nan")
    threshold = max(2.0 * sem, threshold_fraction * float(np.mean(baseline)) if relative else threshold_fraction)
    wins = int((difference > threshold).sum())
    return {"mean": float(difference.mean()), "sd": float(difference.std(ddof=1)) if len(difference) > 1 else 0.0,
            "sem": sem, "threshold": threshold, "wins": wins, "n": len(difference)}


def main() -> int:
    """EN: entry point. CN: 入口。"""
    done = _done()
    if not done:
        raise SystemExit(f"no completed runs under {OUT}")
    table: dict[tuple[str, int, str, int], dict[str, object]] = {_key(payload): payload for payload in done}
    per_seed = OUT / "section4_per_seed.csv"
    with per_seed.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "width", "arm", "seed", "nfe", "in_support", "coverage", "exact_w2",
                         "sliced_w2", "straightness"])
        for payload in done:
            config = payload["config"]
            for row in payload["rows"]:  # type: ignore[index]
                writer.writerow([config["dataset"], config["width"], config["arm"], config["seed"],
                                 int(row["nfe"]), row["in_support"], row["coverage"], row["exact_w2"],
                                 row["sliced_w2"], row["straightness"]])
    print(f"wrote {per_seed}")
    lines: list[str] = [
        "# Section 4 report — amended Level 0",
        "",
        "Generated from `done.json`; no training. The gate was not rerun. Primary metric by target: "
        "checkerboard4 = in-support; gaussians25 = mode coverage; pinwheel5 = in-support. Exact W2 and sliced W2 "
        "are secondary. Floors/references are in `level0_metrics.py`.",
        "",
        "## NFE 4 means over seeds",
        "",
        "| target | width | arm | n | primary | exact W2 | sliced W2 | in-support | coverage |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in TARGETS:
        for width in WIDTHS:
            for arm in ARMS:
                seeds = sorted(seed for (target, w, a, seed) in table if (target, w, a) == (name, width, arm))
                if not seeds:
                    continue
                primary = PRIMARY[name]
                primary_values = [float(_nfe4(table[(name, width, arm, seed)])[primary]) for seed in seeds]
                exact = [float(_nfe4(table[(name, width, arm, seed)])["exact_w2"]) for seed in seeds]
                sliced = [float(_nfe4(table[(name, width, arm, seed)])["sliced_w2"]) for seed in seeds]
                inside = [float(_nfe4(table[(name, width, arm, seed)])["in_support"]) for seed in seeds]
                cover = [float(_nfe4(table[(name, width, arm, seed)])["coverage"]) for seed in seeds]
                lines.append(f"| {name} | {width} | {arm} | {len(seeds)} | {_mean_sd(primary_values)} | "
                             f"{_mean_sd(exact)} | {_mean_sd(sliced)} | {_mean_sd(inside)} | {_mean_sd(cover)} |")

    lines += ["", "## Paired decision at NFE 4", "",
              "A method helps when it beats the per-seed best of `w2`/`w2_pool` by more than "
              "max(2 SEM, 0.05 absolute for fractions) in at least 4/5 seeds. Learned-cost arms must also beat "
              "their control.", "",
              "| target | width | arm | primary | mean gain | sd | SEM | threshold | wins | control ok | verdict |",
              "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    verdicts: list[dict[str, object]] = []
    for name in TARGETS:
        for width in WIDTHS:
            primary = PRIMARY[name]
            seeds = sorted({seed for (target, w, arm, seed) in table if (target, w) == (name, width)})
            if len(seeds) < 5:
                continue
            best_base = np.asarray([max(float(_nfe4(table[(name, width, "w2", seed)])[primary]),
                                        float(_nfe4(table[(name, width, "w2_pool", seed)])[primary]))
                                    for seed in seeds])
            for arm in ARMS:
                if arm in ("independent", "w2", "w2_pool") or "control" in arm:
                    continue
                arm_seeds = sorted(seed for (target, w, a, seed) in table if (target, w, a) == (name, width, arm))
                if len(arm_seeds) < len(seeds):
                    continue
                values = [float(_nfe4(table[(name, width, arm, seed)])[primary]) for seed in seeds]
                stats = _paired(values, best_base.tolist(), threshold_fraction=0.05)
                control_ok = True
                control_note = "—"
                if arm in LEARNED:
                    control = LEARNED[arm]
                    control_seeds = sorted(seed for (target, w, a, seed) in table
                                           if (target, w, a) == (name, width, control))
                    if set(seeds).issubset(control_seeds):
                        control_values = [float(_nfe4(table[(name, width, control, seed)])[primary]) for seed in seeds]
                        control_stats = _paired(values, control_values, threshold_fraction=0.05)
                        control_ok = control_stats["wins"] >= 4
                        control_note = f"{control_stats['wins']}/5"
                    else:
                        control_ok = False
                        control_note = "missing"
                helps = stats["wins"] >= 4 and control_ok
                verdicts.append({"target": name, "width": width, "arm": arm, "helps": helps,
                                 "informative": (name, width) in INFORMATIVE,
                                 "gain": stats["mean"], "wins": stats["wins"], "threshold": stats["threshold"]})
                lines.append(f"| {name} | {width} | {arm} | {primary} | {stats['mean']:+.4f} | {stats['sd']:.4f} | "
                             f"{stats['sem']:.4f} | {stats['threshold']:.4f} | {stats['wins']}/5 | {control_note} | "
                             f"{'pass' if helps else 'no'} |")

    lines += ["", "## Plan properties", "",
              "| target | width | arm | distinct | MSD | exact-W2 agreement | drift mean | drift final | entropy mean |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in TARGETS:
        for width in WIDTHS:
            for arm in ARMS:
                seeds = sorted(seed for (target, w, a, seed) in table if (target, w, a) == (name, width, arm))
                if not seeds:
                    continue
                def _mean(key: str) -> str:
                    values = [float(table[(name, width, arm, seed)].get("plan", {}).get(key, float("nan")))  # type: ignore[union-attr]
                              for seed in seeds]
                    values = [value for value in values if math.isfinite(value)]
                    return f"{np.mean(values):.4f}" if values else "—"
                metrics = [table[(name, width, arm, seed)]["metrics"] for seed in seeds]  # type: ignore[index]
                drift_mean = [float(m.get("drift_mean", float("nan"))) for m in metrics]
                drift_final = [float(m.get("drift_final", float("nan"))) for m in metrics]
                entropy = [float(m.get("plan_entropy_mean", float("nan"))) for m in metrics]
                fmt = lambda values: f"{np.nanmean(values):.4f}" if any(np.isfinite(values)) else "—"  # noqa: E731
                lines.append(f"| {name} | {width} | {arm} | {_mean('plan_distinct')} | {_mean('plan_msd')} | "
                             f"{_mean('plan_w2_agreement')} | {fmt(drift_mean)} | {fmt(drift_final)} | {fmt(entropy)} |")

    lines += ["", "## Verdict", "",
              "A method is credited only on an informative instance, at NFE 4, if the table above says `pass`; for "
              "learned costs the control must also be beaten. Pinwheel5 w64 is secondary.", ""]
    credited = [row for row in verdicts if row["helps"] and row["informative"]]
    lines.append("Credited methods: " +
                 (", ".join(f"{row['target']} w{row['width']} {row['arm']}" for row in credited)
                  if credited else "none") + ".")
    lines += ["", "## Not run", "",
              "Gate rerun; 1024-pool learned costs; imitation cost; Level 1; Level 2; CIFAR; HELLO; SOTA. "
              "The six instances are the only ones reported."]
    (OUT / "SECTION4_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "section4_summary.json").write_text(json.dumps({"credited": credited, "verdicts": verdicts}, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"wrote {OUT / 'SECTION4_REPORT.md'}")
    print(f"wrote {OUT / 'section4_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
