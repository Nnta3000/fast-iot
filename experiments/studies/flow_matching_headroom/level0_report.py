"""
EN: **Level 0 gate report: per-seed table, paired gate arithmetic and verdict.**

    Reads only `done.json` files written by `level0_gate.py`; writes `gate_table.csv` and
    `GATE_REPORT.md` under the same output directory. No training and no GPU use.

CN: **Level 0 gate 报告：逐 seed 表、配对 gate 算术与判据。** 只读取 `level0_gate.py` 写的
    `done.json`，在同一输出目录写 `gate_table.csv` 与 `GATE_REPORT.md`；不训练、不用 GPU。

    python -m experiments.studies.flow_matching_headroom.level0_report
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

OUT = Path("experiments/out/flow_matching_headroom/level0_gate")
TARGETS = ("checkerboard4", "gaussians25", "pinwheel5")
WIDTHS = (16, 64)
ARMS = ("independent", "w2", "w2_pool", "reflow")
NFE = (1, 2, 4, 8)


def _done() -> list[dict[str, object]]:
    """EN: all completed runs. CN: 所有完成运行。"""
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((OUT / "runs").glob("*/done.json"))]


def _mean_sd(values: list[float]) -> str:
    """EN: mean±sd. CN: mean±sd。"""
    array = np.asarray(values, dtype=np.float64)
    return f"{array.mean():.3f}±{array.std(ddof=1):.3f}" if array.size > 1 else f"{array.mean():.3f}"


def _write_csv(done: list[dict[str, object]]) -> None:
    """EN: one row per seed and NFE. CN: 每个 seed 与 NFE 一行。"""
    path = OUT / "gate_table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "width", "arm", "seed", "nfe", "sw2", "floor_sw2", "straightness",
                         "train_seconds", "coupling_seconds", "plan_seconds", "plans", "distinct"])
        for payload in done:
            config = payload["config"]
            metrics = payload["metrics"]
            for row in payload["rows"]:  # type: ignore[index]
                writer.writerow([config["dataset"], config["width"], config["arm"], config["seed"],
                                 int(row["nfe"]), row["sw2"], row["floor_sw2"], row["straightness"],
                                 metrics.get("train_seconds", float("nan")),
                                 metrics.get("coupling_seconds", float("nan")),
                                 metrics.get("plan_seconds", float("nan")),
                                 metrics.get("plans", float("nan")),
                                 metrics.get("distinct", float("nan"))])
    print(f"wrote {path}")


def _table(done: list[dict[str, object]]) -> dict[tuple[str, int, str], dict[int, dict[int, float]]]:
    """EN: (target, width, arm) -> seed -> nfe -> sw2. CN: 同上。"""
    table: dict[tuple[str, int, str], dict[int, dict[int, float]]] = {}
    for payload in done:
        config = payload["config"]
        key = (str(config["dataset"]), int(config["width"]), str(config["arm"]))
        seed = int(config["seed"])
        table.setdefault(key, {})[seed] = {int(row["nfe"]): float(row["sw2"]) for row in payload["rows"]}  # type: ignore[index]
    return table


def main() -> int:
    """EN: entry point. CN: 入口。"""
    done = _done()
    if not done:
        raise SystemExit(f"no completed runs under {OUT}")
    _write_csv(done)
    table = _table(done)
    lines: list[str] = ["# Level 0 gate report", "",
                        "Generated from `done.json`; no training. Lower sliced W2 is better.", ""]
    lines += ["## Per-arm means over seeds", "",
              "| target | width | arm | n | NFE1 | NFE2 | NFE4 | NFE8 |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in TARGETS:
        for width in WIDTHS:
            for arm in ARMS:
                seeds = table.get((name, width, arm), {})
                if not seeds:
                    continue
                cells = []
                for nfe in NFE:
                    values = [seeds[seed][nfe] for seed in sorted(seeds) if nfe in seeds[seed]]
                    cells.append(_mean_sd(values) if values else "—")
                lines.append(f"| {name} | {width} | {arm} | {len(seeds)} | " + " | ".join(cells) + " |")
    lines += ["", "## Straightness at NFE 8", "",
              "| target | width | arm | straightness |", "| --- | ---: | --- | ---: |"]
    for name in TARGETS:
        for width in WIDTHS:
            for arm in ARMS:
                values = [float(row["straightness"]) for payload in done
                          if payload["config"]["dataset"] == name and int(payload["config"]["width"]) == width
                          and payload["config"]["arm"] == arm
                          for row in payload["rows"] if int(row["nfe"]) == 8]  # type: ignore[index]
                if values:
                    lines.append(f"| {name} | {width} | {arm} | {_mean_sd(values)} |")
    lines += ["", "## Gate arithmetic at NFE 2", "",
              "| target | width | floor | 3x floor | best base (median) | base ok | arm | paired gain | sd | SEM | threshold | wins |",
              "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    verdicts: list[tuple[str, int, bool]] = []
    for name in TARGETS:
        for width in WIDTHS:
            arms = {arm: table.get((name, width, arm), {}) for arm in ARMS}
            seeds = sorted(set(arms["w2"]) & set(arms["w2_pool"]) & set(arms["reflow"]))
            if len(seeds) < 5:
                continue
            floor = float(next(payload["metrics"]["floor_sw2"] for payload in done
                               if payload["config"]["dataset"] == name and int(payload["config"]["width"]) == width
                               and payload["config"]["arm"] == "w2"))  # type: ignore[index]
            base = np.asarray([arms["w2"][seed][2] for seed in seeds])
            best = np.minimum(base, np.asarray([arms["w2_pool"][seed][2] for seed in seeds]))
            base_ok = float(np.median(best)) > 3.0 * floor
            gains = {}
            for arm in ("w2_pool", "reflow"):
                difference = np.asarray([arms[arm][seed][2] - arms["w2"][seed][2] for seed in seeds])
                sem = float(difference.std(ddof=1) / math.sqrt(len(difference)))
                threshold = max(2.0 * sem, 0.05 * float(base.mean()))
                wins = int((difference < -threshold).sum())
                gains[arm] = (float(difference.mean()), float(difference.std(ddof=1)), sem, threshold, wins)
            passed = base_ok and any(gains[arm][4] >= 4 for arm in gains)
            verdicts.append((name, width, passed))
            for arm in ("w2_pool", "reflow"):
                mean, sd, sem, threshold, wins = gains[arm]
                lines.append(f"| {name} | {width} | {floor:.4f} | {3*floor:.4f} | {np.median(best):.4f} | "
                             f"{'yes' if base_ok else 'no'} | {arm} | {mean:+.4f} | {sd:.4f} | {sem:.4f} | "
                             f"{threshold:.4f} | {wins}/5 |")
            lines.append(f"| **{name}** | **{width}** | | | | | **verdict** | | | | | "
                         f"**{'PASS' if passed else 'no'}** |")
    lines += ["", "## Per-seed NFE2 values", "",
              "| target | width | seed | w2 | w2_pool | reflow |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in TARGETS:
        for width in WIDTHS:
            arms = {arm: table.get((name, width, arm), {}) for arm in ARMS}
            for seed in sorted(set(arms["w2"]) & set(arms["w2_pool"]) & set(arms["reflow"])):
                lines.append(f"| {name} | {width} | {seed} | {arms['w2'][seed][2]:.4f} | "
                             f"{arms['w2_pool'][seed][2]:.4f} | {arms['reflow'][seed][2]:.4f} |")
    lines += ["", "## Verdict", "",
              "Passing instances: " + (", ".join(f"{name} w{width}" for name, width, passed in verdicts if passed)
                                       if any(passed for _, _, passed in verdicts) else "none") + ".", "",
              "If none passes, Section 4 is not run (pre-registered stop rule)."]
    report = OUT / "GATE_REPORT.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
