"""
EN: Compare the joint soft-target arms with the fixed-L2 soft-target control and the hard-pair L2 baseline.
CN: 将联合 soft-target 臂与固定 L2 soft-target 控制及 hard-pair L2 基线比较。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path("experiments/out/flow_matching_cost_learning")
NFES = (1, 2, 5, 10, 50)


def _load(path: Path) -> list[dict]:
    """EN: records. CN: 记录。"""
    return json.loads(path.read_text())["records"]


def _table(records: list[dict]) -> dict[tuple[str, str, int], dict[int, float]]:
    """EN: (dataset, arm, seed) -> nfe -> sw2. CN: 同上。"""
    table: dict[tuple[str, str, int], dict[int, float]] = defaultdict(dict)
    for record in records:
        config = record["config"]
        if config.get("sampler") != "euler" or int(config.get("steps", -1)) != 10000:
            continue
        nfe = int(config.get("nfe", -1))
        if nfe in NFES and "sw2" in record["metrics"]:
            table[(record["geometry"], record["arm"], int(record["draw"]))][nfe] = record["metrics"]["sw2"]
    return table


def _mean_sd(values: list[float]) -> str:
    """EN: mean±sd. CN: mean±sd。"""
    array = np.asarray(values, dtype=float)
    return f"{array.mean():.4f}±{array.std(ddof=1):.4f}" if array.size > 1 else f"{array.mean():.4f}"


def main() -> int:
    """EN: entry point. CN: 入口。"""
    soft = _load(OUT / "soft_target" / "records.json")
    hard = _load(OUT / "fixed_costs" / "records.json")
    table = _table([*soft, *hard])
    for dataset in ("eight_gaussians", "two_moons"):
        print(f"\n== {dataset} (10k, Euler sliced W2)")
        print(f"{'arm':18s} " + " ".join(f"{'NFE'+str(n):>16s}" for n in NFES))
        for arm in ("soft_l2", "soft_diag", "soft_maha", "cost_l2"):
            seeds = sorted({seed for (name, label, seed) in table if name == dataset and label == arm})
            if not seeds:
                continue
            cells = [np.array([table[(dataset, arm, seed)][nfe] for seed in seeds
                               if nfe in table.get((dataset, arm, seed), {})]) for nfe in NFES]
            print(f"{arm:18s} " + " ".join(f"{_mean_sd(cell.tolist()):>16s}" if cell.size else f"{'—':>16s}"
                                           for cell in cells))
        print("paired (same seed; negative is better):")
        for arm, base in (("soft_diag", "soft_l2"), ("soft_maha", "soft_l2")):
            for nfe in NFES:
                values = []
                for (name, label, seed), cells in table.items():
                    if name == dataset and label == arm and nfe in cells:
                        other = table.get((dataset, base, seed), {}).get(nfe)
                        if other is not None:
                            values.append(cells[nfe] - other)
                if len(values) >= 2:
                    array = np.asarray(values)
                    print(f"  {arm:12s} - {base:7s} NFE{nfe:2d}: {array.mean():+.4f}±{array.std(ddof=1):.4f}  "
                          f"better {int((array < 0).sum())}/{array.size}")
        for nfe in (1, 2, 5, 10, 50):
            values = []
            for (name, label, seed), cells in table.items():
                if name == dataset and label == "soft_l2" and nfe in cells:
                    other = table.get((dataset, "cost_l2", seed), {}).get(nfe)
                    if other is not None:
                        values.append(cells[nfe] - other)
            if len(values) >= 2:
                array = np.asarray(values)
                print(f"  soft_l2 - hard_l2 NFE{nfe:2d}: {array.mean():+.4f}±{array.std(ddof=1):.4f}  "
                      f"better {int((array < 0).sum())}/{array.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
