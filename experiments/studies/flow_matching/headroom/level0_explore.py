"""
EN: **Exploratory analysis for the amended Level 0 Section 4.** All tables here are labelled EXPLORATORY and were
    chosen after seeing the checkerboard results. They do not change the frozen arms, metrics or thresholds.

    Produces: paired per-seed differences for all four metrics at NFE 2/4/8; learned-cost start/end diagnostics;
    per-region occupancy; and the post-gaussians stopping-rule check.

CN: **修订版 Level 0 Section 4 的探索性分析。** 所有表都标为 EXPLORATORY，是在看过 checkerboard 结果后选的；
    不改变冻结的臂、指标或阈值。输出配对差异、learned cost 诊断、区域占比与停止规则检查。

    python -m experiments.studies.flow_matching.headroom.level0_explore
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.studies.flow_matching.coupling.run import VelocityMLP, _rollout
from experiments.studies.flow_matching.coupling.seeds import seed_int
from experiments.studies.flow_matching.headroom.level0_gate import TARGETS, WIDTHS, _data_for, _step_batch, _streams_for
from experiments.studies.flow_matching.headroom.level0_metrics import (
    MODE_COUNT,
    _GAUSSIAN_CENTRES,
    _PINWHEEL_ANGLES,
    _PINWHEEL_RADIUS,
    _PINWHEEL_SIGMA_PERP,
)
from experiments.studies.flow_matching.headroom.level0_section4 import (
    ARMS,
    COST_ITERS,
    PLAN_POOL,
    LinearCost,
    MlpCost,
    _sinkhorn_grad,
    _w2_columns,
)

OUT = Path("experiments/out/flow_matching_headroom/level0_section4")
GATE = Path("experiments/out/flow_matching_headroom/level0_gate")
NFE = (2, 4, 8)
METRICS = ("in_support", "coverage", "exact_w2", "sliced_w2")
MODELLED = tuple(spec.name for spec in ARMS if spec.method != "reuse")
LEARNED = {
    "learned_cost_128_p1e-3": "linear",
    "learned_cost_128_p1e-2": "linear",
    "learned_cost_mlp_128_p1e-3": "mlp",
    "learned_cost_mlp_128_p1e-2": "mlp",
    "learned_cost_control_p1e-3": "control",
    "learned_cost_control_p1e-2": "control",
}


def _done() -> list[dict[str, object]]:
    """EN: completed runs. CN: 完成的运行。"""
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((OUT / "runs").glob("*/done.json"))]


def _rows(payload: dict[str, object]) -> dict[int, dict[str, float]]:
    """EN: NFE -> metrics. CN: NFE -> 指标。"""
    return {int(row["nfe"]): row for row in payload["rows"]}  # type: ignore[index]


def _mean_sd(values: list[float]) -> str:
    """EN: mean±sd. CN: mean±sd。"""
    array = np.asarray(values, dtype=np.float64)
    return f"{array.mean():+.4f}±{array.std(ddof=1):.4f}"


def paired() -> None:
    """EN: paired per-seed differences against the best per-seed baseline. CN: 对每个 seed 最优基线的配对差。"""
    done = _done()
    table = {(str(p["config"]["dataset"]), int(p["config"]["width"]), str(p["config"]["arm"]),
              int(p["config"]["seed"])): _rows(p) for p in done}
    lines = ["# EXPLORATORY — paired differences against the best baseline", "",
             "Chosen after seeing checkerboard results; does not change the frozen rule. Positive improvement is "
             "better for in-support/coverage; for exact/sliced W2 the sign is flipped so positive is also better.", "",
             "| target | width | arm | metric | NFE2 mean±sd | n+ | NFE4 mean±sd | n+ | NFE8 mean±sd | n+ |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    csv_path = OUT / "exploratory_paired.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "width", "arm", "metric", "nfe", "mean", "sd", "n_improved"])
        for name in TARGETS:
            for width in WIDTHS:
                seeds = sorted({seed for (t, w, a, seed) in table if (t, w) == (name, width)})
                if len(seeds) < 5:
                    continue
                base = {}
                for seed in seeds:
                    base[seed] = {
                        "in_support": {nfe: max(table[(name, width, "w2", seed)][nfe]["in_support"],
                                                table[(name, width, "w2_pool", seed)][nfe]["in_support"])
                                       for nfe in NFE},
                        "coverage": {nfe: max(table[(name, width, "w2", seed)][nfe]["coverage"],
                                              table[(name, width, "w2_pool", seed)][nfe]["coverage"])
                                     for nfe in NFE},
                        "exact_w2": {nfe: min(table[(name, width, "w2", seed)][nfe]["exact_w2"],
                                              table[(name, width, "w2_pool", seed)][nfe]["exact_w2"])
                                     for nfe in NFE},
                        "sliced_w2": {nfe: min(table[(name, width, "w2", seed)][nfe]["sliced_w2"],
                                               table[(name, width, "w2_pool", seed)][nfe]["sliced_w2"])
                                      for nfe in NFE},
                    }
                for arm in MODELLED:
                    if not all((name, width, arm, seed) in table for seed in seeds):
                        continue
                    for metric in METRICS:
                        cells, counts = [], []
                        for nfe in NFE:
                            values = []
                            for seed in seeds:
                                method = table[(name, width, arm, seed)][nfe][metric]
                                reference = base[seed][metric][nfe]
                                values.append(method - reference if metric in ("in_support", "coverage")
                                              else reference - method)
                            cells.append(_mean_sd(values))
                            counts.append(sum(value > 0 for value in values))
                            writer.writerow([name, width, arm, metric, nfe, float(np.mean(values)),
                                             float(np.std(values, ddof=1)), counts[-1]])
                        lines.append(f"| {name} | {width} | {arm} | {metric} | {cells[0]} | {counts[0]}/5 | "
                                     f"{cells[1]} | {counts[1]}/5 | {cells[2]} | {counts[2]}/5 |")
    lines += ["", "**Calibration note.** On checkerboard4 w16, the gap between `independent` and the best baseline is "
              "0.052 in-support (0.518 vs 0.570 at NFE4). The frozen absolute threshold is 0.05, i.e. as large as "
              "that entire gap. The frozen rule therefore cannot detect an effect smaller than almost the whole "
              "independent-to-best-baseline difference; the n+ counts above are the exploratory complement."]
    (OUT / "EXPLORATORY_PAIRED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'EXPLORATORY_PAIRED.md'} and {csv_path}")


def _plan_agreement(plan: torch.Tensor, pool_x0: torch.Tensor, pool_x1: torch.Tensor, seed: int) -> tuple[float, float]:
    """EN: sampled plan agreement with exact W2 and normalised entropy. CN: 采样计划与精确 W2 一致率及归一化熵。"""
    exact = _w2_columns(pool_x0, pool_x1)
    generator = torch.Generator(device=plan.device).manual_seed(seed_int("explore-plan", seed))
    rows = torch.randint(0, PLAN_POOL, (256,), generator=generator, device=plan.device)
    columns = torch.multinomial(plan.detach()[rows], 1, generator=generator).squeeze(1)
    agreement = float((columns == exact[rows]).float().mean())
    entropy = float(-(plan.detach() * torch.log(plan.detach().clamp_min(1e-12))).sum()
                    / math.log(PLAN_POOL * PLAN_POOL))
    return agreement, entropy


def learned() -> None:
    """EN: start/end learned-cost diagnostics; the middle snapshot was not recorded by the running code. CN: learned cost 起止诊断；运行代码未保存中点。"""
    done = _done()
    table = {(str(p["config"]["dataset"]), int(p["config"]["width"]), str(p["config"]["arm"]),
              int(p["config"]["seed"])): p for p in done}
    lines = ["# EXPLORATORY — learned-cost diagnostics", "",
             "Chosen after seeing checkerboard results. `start` is the identity-initialised cost; `end` is the final "
             "saved cost. **The running code did not save a mid-training cost snapshot**, so the requested middle "
             "value is N/A rather than fabricated. Drift is the identity penalty; entropy is normalised by log(128²); "
             "agreement is the sampled-pair match to exact W2 on the same 128-point pool.", "",
             "| target | width | arm | penalty | drift mean | drift final | entropy start | entropy mean | entropy final | "
             "agreement start | agreement end |", "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in TARGETS:
        for width in WIDTHS:
            seeds = sorted({seed for (t, w, a, seed) in table if (t, w) == (name, width)})
            if not seeds:
                continue
            data = _data_for(name)
            start_agreements: list[float] = []
            start_entropies: list[float] = []
            x0 = x1 = None
            for seed in seeds:
                streams = _streams_for(name, seed)
                x0_np, x1_np, _ = _step_batch(streams, data, 0)
                x0 = torch.as_tensor(x0_np[:PLAN_POOL], dtype=torch.float32)
                x1 = torch.as_tensor(x1_np[:PLAN_POOL], dtype=torch.float32)
                identity_plan = _sinkhorn_grad(((x0[:, None] - x1[None]) ** 2).sum(-1), rel_reg=0.1,
                                               iters=COST_ITERS)
                agreement, entropy = _plan_agreement(identity_plan, x0, x1, seed)
                start_agreements.append(agreement)
                start_entropies.append(entropy)
            start_agreement = float(np.mean(start_agreements))
            start_entropy = float(np.mean(start_entropies))
            assert x0 is not None and x1 is not None
            for arm, kind in LEARNED.items():
                if not all((name, width, arm, seed) in table for seed in seeds):
                    continue
                metrics = [table[(name, width, arm, seed)]["metrics"] for seed in seeds]  # type: ignore[index]
                drift_mean = np.mean([float(m.get("drift_mean", float("nan"))) for m in metrics])
                drift_final = np.mean([float(m.get("drift_final", float("nan"))) for m in metrics])
                entropy_mean = np.mean([float(m.get("plan_entropy_mean", float("nan"))) for m in metrics])
                agreements = [float(table[(name, width, arm, seed)].get("plan", {}).get("plan_w2_agreement", float("nan")))  # type: ignore[union-attr]
                              for seed in seeds]
                final_agreement = float(np.nanmean(agreements))
                # Final entropy from the saved cost state, averaged over seeds.
                final_entropies = []
                for seed in seeds:
                    path = OUT / "runs" / f"{name}_w{width}_s{seed}_{arm}" / "state.pt"
                    payload = torch.load(path, map_location="cpu", weights_only=False)
                    cost = LinearCost() if kind == "linear" else MlpCost()
                    cost.load_state_dict(payload["method"]["cost"])
                    streams_seed = _streams_for(name, seed)
                    x0_np, x1_np, _ = _step_batch(streams_seed, data, 0)
                    pool_x0 = torch.as_tensor(x0_np[:PLAN_POOL], dtype=torch.float32)
                    pool_x1 = torch.as_tensor(x1_np[:PLAN_POOL], dtype=torch.float32)
                    with torch.no_grad():
                        plan = _sinkhorn_grad(cost(pool_x0, pool_x1), rel_reg=0.1, iters=COST_ITERS)
                        final_entropies.append(float(-(plan * torch.log(plan.clamp_min(1e-12))).sum()
                                                     / math.log(PLAN_POOL * PLAN_POOL)))
                lines.append(f"| {name} | {width} | {arm} | {kind} | {drift_mean:.4f} | {drift_final:.4f} | "
                             f"{start_entropy:.4f} | {entropy_mean:.4f} | {np.mean(final_entropies):.4f} | "
                             f"{start_agreement:.4f} | {final_agreement:.4f} |")
    (OUT / "EXPLORATORY_LEARNED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'EXPLORATORY_LEARNED.md'}")


def _model(name: str, width: int, seed: int, arm: str) -> VelocityMLP:
    """EN: load an arm's evaluation EMA. CN: 载入臂的评估 EMA。"""
    path = (GATE if arm in ("independent", "w2", "w2_pool") else OUT) / "runs" / f"{name}_w{width}_s{seed}_{arm}" / "state.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = VelocityMLP(dim=2, hidden=int(width))
    model.load_state_dict(payload["ema"])
    model.eval()
    return model


def _region_fractions(points: np.ndarray, name: str) -> np.ndarray:
    """EN: fraction in each target region (checkerboard black squares / 25 centres / 5 arms). CN: 每个目标区域的样本比例。"""
    if name == "checkerboard4":
        index = np.floor(points + 2.0).astype(np.int64)
        inside = np.all((points >= -2) & (points <= 2), axis=1)
        index = np.clip(index, 0, 3)
        black = (index[:, 0] + index[:, 1]) % 2 == 0
        values = []
        for i in range(4):
            for j in range(4):
                if (i + j) % 2 == 0:
                    values.append(float(np.sum(inside & black & (index[:, 0] == i) & (index[:, 1] == j)) / len(points)))
        return np.asarray(values)
    if name == "gaussians25":
        distance = ((points[:, None, :] - _GAUSSIAN_CENTRES[None, :, :]) ** 2).sum(-1)
        labels = np.argmin(distance, axis=1)
        inside = np.sqrt(distance[np.arange(len(points)), labels]) <= 0.2
        return np.asarray([float(np.sum(inside & (labels == k)) / len(points)) for k in range(25)])
    values = []
    for angle in _PINWHEEL_ANGLES:
        along = points[:, 0] * math.cos(angle) + points[:, 1] * math.sin(angle)
        across = -points[:, 0] * math.sin(angle) + points[:, 1] * math.cos(angle)
        values.append(float(np.sum((along >= 0) & (along <= _PINWHEEL_RADIUS) &
                                   (np.abs(across) <= _PINWHEEL_SIGMA_PERP)) / len(points)))
    return np.asarray(values)


def occupancy() -> None:
    """EN: per-region occupancy at NFE4 vs true proportions. CN: NFE4 各区域占比与真实比例。"""
    lines = ["# EXPLORATORY — per-region occupancy at NFE 4", "",
             "Chosen after seeing checkerboard results. Fractions are counts divided by all 4,096 generated samples; "
             "regions can overlap for pinwheel, so columns need not sum to one. True proportion is 1/8 per black "
             "square, 1/25 per Gaussian centre, and 1/5 per pinwheel arm.", "",
             "| target | width | arm | max region | min region | true | max deviation |", "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    csv_path = OUT / "exploratory_occupancy.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "width", "arm", "seed", "region", "fraction", "true"])
        for name in TARGETS:
            for width in WIDTHS:
                seeds = sorted({int(p["config"]["seed"]) for p in _done() if p["config"]["dataset"] == name and int(p["config"]["width"]) == width})
                if len(seeds) < 5:
                    continue
                true = 1.0 / MODE_COUNT[name]
                for arm in [spec.name for spec in ARMS]:
                    paths = [(GATE if arm in ("independent", "w2", "w2_pool") else OUT) / "runs" /
                             f"{name}_w{width}_s{seed}_{arm}" / "state.pt" for seed in seeds]
                    if not all(path.exists() for path in paths):
                        continue
                    per_seed = []
                    for seed, path in zip(seeds, paths):
                        payload = torch.load(path, map_location="cpu", weights_only=False)
                        model = VelocityMLP(dim=2, hidden=int(width))
                        model.load_state_dict(payload["ema"])
                        model.eval()
                        samples, _ = _rollout(model, nfe=4, sampler="euler", device="cpu", seed=seed + 1, points=4096)
                        fractions = _region_fractions(samples, name)
                        per_seed.append(fractions)
                        for region, value in enumerate(fractions):
                            writer.writerow([name, width, arm, seed, region, float(value), true])
                    mean = np.mean(np.asarray(per_seed), axis=0)
                    lines.append(f"| {name} | {width} | {arm} | {mean.max():.4f} | {mean.min():.4f} | {true:.4f} | "
                                 f"{np.abs(mean - true).max():.4f} |")
    (OUT / "EXPLORATORY_OCCUPANCY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'EXPLORATORY_OCCUPANCY.md'} and {csv_path}")


def stopping() -> None:
    """EN: post-gaussians stopping rule, raw >0 improvements. CN: gaussians 后停止规则，原始 >0 改进。"""
    done = _done()
    table = {(str(p["config"]["dataset"]), int(p["config"]["width"]), str(p["config"]["arm"]),
              int(p["config"]["seed"])): _rows(p) for p in done}
    lines = ["# Post-gaussians stopping rule", "",
             "For each model-aligned arm and width, count seeds where the arm improves at least one of in-support or "
             "coverage **and** exact W2 over the per-seed best of `w2`/`w2_pool`, at NFE4, both strictly >0. "
             "The rule says stop if no arm reaches 3/5 on either width. Control arms are diagnostics, not candidate "
             "methods, and are excluded from this check.", "",
             "| target | width | arm | struct improved | exact improved | both |", "| --- | ---: | --- | ---: | ---: | ---: |"]
    any_pass = False
    for name in ("checkerboard4", "gaussians25"):
        for width in WIDTHS:
            seeds = sorted({seed for (t, w, a, seed) in table if (t, w) == (name, width)})
            if len(seeds) < 5:
                continue
            for arm in MODELLED:
                if "control" in arm:
                    continue
                if not all((name, width, arm, seed) in table for seed in seeds):
                    continue
                struct = exact = both = 0
                for seed in seeds:
                    baseline_in = max(table[(name, width, "w2", seed)][4]["in_support"],
                                      table[(name, width, "w2_pool", seed)][4]["in_support"])
                    baseline_cov = max(table[(name, width, "w2", seed)][4]["coverage"],
                                       table[(name, width, "w2_pool", seed)][4]["coverage"])
                    baseline_exact = min(table[(name, width, "w2", seed)][4]["exact_w2"],
                                         table[(name, width, "w2_pool", seed)][4]["exact_w2"])
                    row = table[(name, width, arm, seed)][4]
                    struct_ok = row["in_support"] > baseline_in or row["coverage"] > baseline_cov
                    exact_ok = row["exact_w2"] < baseline_exact
                    struct += int(struct_ok)
                    exact += int(exact_ok)
                    both += int(struct_ok and exact_ok)
                if both >= 3:
                    any_pass = True
                lines.append(f"| {name} | {width} | {arm} | {struct}/5 | {exact}/5 | {both}/5 |")
    lines += ["", f"**Stopping-rule outcome:** {'an arm reaches 3/5; the rule does not trigger a stop.' if any_pass else 'no arm reaches 3/5 on either width; the rule says STOP the toy study.'}"]
    (OUT / "STOPPING_RULE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'STOPPING_RULE.md'}")


def main() -> int:
    """EN: entry point. CN: 入口。"""
    paired()
    learned()
    occupancy()
    stopping()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
