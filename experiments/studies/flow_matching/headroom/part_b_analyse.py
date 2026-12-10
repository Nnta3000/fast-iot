"""
EN: Part B pool-size analysis: P=8192 versus the P=128 Sinkhorn baseline; exact P=512 check; plan-reuse control.
CN: Part B 池大小分析：P=8192 对 P=128 Sinkhorn 基线；P=512 exact 检查；plan-reuse 控制。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("experiments/out/flow_matching_headroom")
STEPS = 50000


def _records() -> list[dict]:
    """EN: merge all CIFAR records. CN: 合并所有 CIFAR 记录。"""
    rows = []
    for path in sorted(OUT.glob("cifar*/records.json")):
        rows.extend(json.loads(path.read_text())["records"])
    return rows


def _fid(rows: list[dict]) -> dict[tuple[str, int, int], float]:
    """EN: (arm, pool, seed) -> NFE4 FID. CN: 同上。"""
    table: dict[tuple[str, int, int], float] = {}
    for record in rows:
        config = record["config"]
        if int(config.get("steps", -1)) != STEPS or int(config.get("nfe", -1)) != 4:
            continue
        if "fid" in record["metrics"]:
            table[(record["arm"], int(config.get("pool", 128)), int(record["draw"]))] = record["metrics"]["fid"]
    return table


def _mean_sd(values: list[float]) -> str:
    """EN: mean±sd. CN: mean±sd。"""
    array = np.asarray(values)
    return f"{array.mean():.3f}±{array.std(ddof=1):.3f}" if array.size > 1 else f"{array.mean():.3f}"


def _paired(table: dict, left: tuple[str, int], right: tuple[str, int]) -> None:
    """EN: paired NFE4 comparison. CN: NFE4 配对比较。"""
    seeds = sorted({seed for (arm, pool, seed) in table if (arm, pool) in (left, right)})
    differences = np.array([table[(left[0], left[1], seed)] - table[(right[0], right[1], seed)]
                            for seed in seeds
                            if (left[0], left[1], seed) in table and (right[0], right[1], seed) in table])
    if not differences.size:
        print(f"  {left} vs {right}: no paired seeds")
        return
    threshold = max(1.0, 2.0 * differences.std(ddof=1)) if differences.size > 1 else 1.0
    wins = int((differences < -threshold).sum())
    print(f"  {left[0]} p{left[1]} - {right[0]} p{right[1]}: "
          f"{[round(float(x), 2) for x in differences]} mean {differences.mean():+.2f}, "
          f"sd {differences.std(ddof=1) if differences.size > 1 else float('nan'):.2f}, "
          f"T {threshold:.2f}, wins {wins}/{differences.size}")


def main() -> int:
    """EN: entry point. CN: 入口。"""
    rows = _records()
    table = _fid(rows)
    print("NFE4 FID, mean over seeds:")
    groups = sorted({(arm, pool) for arm, pool, _ in table})
    for arm, pool in groups:
        vals = [value for (a, p, seed), value in table.items() if (a, p) == (arm, pool)]
        print(f"  {arm:20s} p{pool:<5d} n={len(vals)} {_mean_sd(vals)}")
    print("\npaired decisions:")
    _paired(table, ("pool_w2_sinkhorn", 8192), ("w2_sinkhorn", 128))
    _paired(table, ("pool_w2_sinkhorn", 2048), ("w2_sinkhorn", 128))
    _paired(table, ("pool_w2_sinkhorn", 512), ("w2_sinkhorn", 128))
    _paired(table, ("pool_w2_sinkhorn", 128), ("w2_sinkhorn", 128))  # reuse-64 control
    _paired(table, ("pool_w2_exact", 512), ("pool_w2_sinkhorn", 512))
    print("\nseed-mean monotonicity (P=512,2048,8192):")
    for pool in (512, 2048, 8192):
        vals = [value for (arm, p, seed), value in table.items()
                if arm == "pool_w2_sinkhorn" and p == pool]
        print(f"  p{pool}: {np.mean(vals):.3f}" if vals else f"  p{pool}: missing")
    print("\nplan diagnostics (nfe=0 rows):")
    for record in rows:
        config = record["config"]
        metrics = record["metrics"]
        if int(config.get("nfe", -1)) == 0 and "pool_plans" in metrics:
            print(f"  {record['arm']} p{config.get('pool')} s{record['draw']}: "
                  f"plans {metrics['pool_plans']:.0f}, distinct {metrics['pool_distinct']:.3f}, "
                  f"plan_s {metrics['pool_plan_seconds']:.1f}, "
                  f"peak {metrics.get('peak_gpu_allocated_gib', float('nan')):.2f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
