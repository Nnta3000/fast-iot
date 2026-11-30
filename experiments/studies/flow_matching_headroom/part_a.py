"""
EN: Part A, read-only cross-evaluated flow-matching loss.  Saved 50k CIFAR checkpoints; fixed held-out pair sets
    (independent, exact W2, Sinkhorn, reflow-own); fixed t grid; no training.  Results are written after each block.
    The reflow teacher endpoints are generated 256 images at a time, under no_grad, and moved to CPU.

CN: Part A，只读交叉 flow-matching loss。固定 held-out 配对（independent、精确 W2、Sinkhorn、reflow own）；固定 t 网格；
    不训练。每个 block 后写结果。reflow teacher 终点按 256 张分块生成，no_grad，结果移到 CPU。

    python -m experiments.studies.flow_matching_headroom.part_a --tag part_a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.harness.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching_headroom.cifar import (
    DiT,
    _commit,
    _emd_pairs,
    _gram,
    _load_uint8,
    _nchw,
    _sinkhorn_log,
)
from experiments.studies.flow_matching_headroom.analyse import CIFAR_STEPS

OUT = Path("experiments/out/flow_matching_headroom")
CHECKPOINTS = Path("/srv/results/fast-iot/experiments/out/flow_matching_headroom")
T_VALUES = (0.05, 0.25, 0.5, 0.75, 0.95)
BATCH = 128
N = 10000
CHUNK = 256

MODELS = {
    "independent": ("cifar_independent", "independent_s{seed}_t50000.pt", (0, 1, 2)),
    "w2_mb": ("cifar_w2_mb", "w2_mb_s{seed}_t50000.pt", (0, 1, 2)),
    "w2_sinkhorn": ("cifar_w2_sinkhorn", "w2_sinkhorn_s{seed}_t50000.pt", (0, 1, 2)),
    "mac_full": ("cifar_mac_full", "mac_full_s{seed}_t50000.pt", (0, 1, 2)),
    "mac_exact": ("cifar_mac_exact", "mac_exact_s{seed}_t50000.pt", (0, 1, 2)),
    "teacher_routed_ot": ("cifar_teacher_ckpt", "teacher_routed_ot_s{seed}_t50000.pt", (0, 1, 2)),
    "reflow_ref": ("cifar_reflow_ckpt", "reflow_ref_s0_t50000.pt", (0,)),
}
OWN = {"independent": "independent", "w2_mb": "w2", "w2_sinkhorn": "sinkhorn", "reflow_ref": "reflow"}


def _checkpoint(arm: str, seed: int) -> Path:
    """EN: checkpoint path. CN: checkpoint 路径。"""
    tag, pattern, _ = MODELS[arm]
    return CHECKPOINTS / tag / pattern.format(seed=seed)


def _load_model(arm: str, seed: int, device: str) -> DiT:
    """EN: load the evaluation EMA. CN: 载入评估 EMA。"""
    saved = torch.load(_checkpoint(arm, seed), map_location=device, weights_only=False)
    model = DiT(dim=256, depth=6).to(device)
    model.load_state_dict(saved["ema_eval"])
    model.eval()
    return model


@torch.no_grad()
def _base(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """EN: fixed noise and held-out test images. CN: 固定噪声与 held-out 测试图。"""
    _, test = _load_uint8()
    x1_test = _nchw(test[:N]).float().div_(127.5).sub_(1.0).to(device)
    generator = torch.Generator(device=device).manual_seed(20261130)
    x0 = torch.randn(N, 3, 32, 32, generator=generator, device=device)
    return x0, x1_test


@torch.no_grad()
def _w2(x0: torch.Tensor, x1_test: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """EN: exact W2 pairs on 128-point batches. CN: 128 点批次上的精确 W2 配对。"""
    x1_pairs = torch.empty_like(x1_test)
    columns = torch.empty(N, dtype=torch.long, device=x0.device)
    for start in range(0, N, BATCH):
        stop = min(start + BATCH, N)
        cost = _gram(x0[start:stop], x1_test[start:stop])
        selected = _emd_pairs(cost)
        columns[start:stop] = selected
        x1_pairs[start:stop] = x1_test[start:stop][selected]
    return x1_pairs, columns


@torch.no_grad()
def _sinkhorn(x0: torch.Tensor, x1_test: torch.Tensor, w2_columns: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """EN: Sinkhorn rule, sampled one column per row. CN: Sinkhorn 规则，每行采样一列。"""
    x1_pairs = torch.empty_like(x1_test)
    columns = torch.empty(N, dtype=torch.long, device=x0.device)
    generator = torch.Generator(device=x0.device).manual_seed(20261131)
    for start in range(0, N, BATCH):
        stop = min(start + BATCH, N)
        cost = _gram(x0[start:stop], x1_test[start:stop])
        plan, _, _ = _sinkhorn_log(cost, 0.1, 300)
        selected = torch.multinomial(plan.float(), 1, generator=generator).squeeze(1)
        columns[start:stop] = selected
        x1_pairs[start:stop] = x1_test[start:stop][selected]
    return x1_pairs, columns


@torch.no_grad()
def _reflow(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """EN: reflow own targets from the saved teacher, 256 images at a time, CPU offload. CN: 用保存的 teacher 生成 reflow own 目标，256 张分块，结果移到 CPU。"""
    saved = torch.load(CHECKPOINTS / "cifar_independent" / "independent_s0_t50000.pt",
                       map_location=device, weights_only=False)
    teacher = DiT(dim=256, depth=6).to(device)
    teacher.load_state_dict(saved["ema_eval"])
    teacher.eval()
    generator = torch.Generator(device=device).manual_seed(20261132)
    noise_parts: list[torch.Tensor] = []
    endpoint_parts: list[torch.Tensor] = []
    for start in range(0, N, CHUNK):
        stop = min(start + CHUNK, N)
        x0 = torch.randn(stop - start, 3, 32, 32, generator=generator, device=device)
        x1 = x0.clone()
        for step in range(20):
            t = torch.full((stop - start, 1, 1, 1), step / 20.0, device=device)
            x1 = x1 + teacher(x1, t) / 20.0
        noise_parts.append(x0.cpu())
        endpoint_parts.append(x1.cpu())
        del x0, x1
        torch.cuda.empty_cache()
    return torch.cat(noise_parts), torch.cat(endpoint_parts)


def _properties(x0: torch.Tensor, x1: torch.Tensor, columns: torch.Tensor,
                w2_columns: torch.Tensor | None) -> dict[str, float]:
    """EN: displacement, distinct partners, agreement with W2. CN: 位移、不同伙伴比例、与 W2 的一致率。"""
    displacement = ((x1 - x0).flatten(1) ** 2).sum(1)
    distinct = float(np.mean([torch.unique(columns[s:s + BATCH]).numel() / min(BATCH, N - s)
                              for s in range(0, N, BATCH)]))
    if w2_columns is None:
        agreement = float("nan")
    else:
        agreement = float(np.mean([(columns[s:s + BATCH] == w2_columns[s:s + BATCH]).float().mean().item()
                                   for s in range(0, N, BATCH)]))
    return {"msd": float(displacement.mean()), "distinct_partners": distinct,
            "agreement_with_w2": agreement}


@torch.no_grad()
def _loss(model: DiT, x0: torch.Tensor, x1: torch.Tensor, t_value: float, device: str) -> float:
    """EN: mean CFM loss at one t; moves chunks to the device. CN: 一个 t 的平均 CFM loss；分块移到设备。"""
    total = 0.0
    count = 0
    for start in range(0, N, BATCH):
        stop = min(start + BATCH, N)
        x0_b = x0[start:stop].to(device)
        x1_b = x1[start:stop].to(device)
        t = torch.full((stop - start, 1, 1, 1), float(t_value), device=device)
        x_t = (1.0 - t) * x0_b + t * x1_b
        error = ((model(x_t, t) - (x1_b - x0_b)) ** 2).flatten(1).mean(1)
        total += float(error.sum())
        count += int(error.numel())
    return total / max(count, 1)


def _write_state(out_dir: Path, props: dict[str, dict[str, float]], records: list[RunRecord], peak: dict[str, float]
                 ) -> None:
    """EN: durable pair properties, records and peak memory. CN: 持久化配对属性、记录与峰值显存。"""
    (out_dir / "pair_properties.json").write_text(json.dumps(props, indent=2) + "\n", encoding="utf-8")
    (out_dir / "part_a_meta.json").write_text(json.dumps(peak, indent=2) + "\n", encoding="utf-8")
    write_records(out_dir / "records.json", records,
                  provenance={"question": "does a lower own-coupling CFM loss go with worse FID?",
                              "pairs": "fixed 10k held-out CIFAR test images; fixed noise",
                              "t": list(T_VALUES), "batch": BATCH, "n_pairs": N,
                              "note": "inference only; no training; own MAC/teacher pairs skipped (coupling weights/bank not saved)",
                              "commit": _commit()})


@torch.no_grad()
def _evaluate_block(out_dir: Path, block: str, pairs: dict[str, torch.Tensor],
                    props: dict[str, dict[str, float]], records: list[RunRecord], device: str,
                    only: tuple[str, ...] | None = None) -> None:
    """EN: evaluate every requested model on one pair block and write immediately. CN: 在一个配对 block 上评估所需模型并立即写出。"""
    arms = [arm for arm in MODELS if only is None or arm in only]
    for arm in arms:
        for seed in MODELS[arm][2]:
            model = _load_model(arm, seed, device)
            for t_value in T_VALUES:
                loss = _loss(model, pairs["x0"], pairs["x1"], t_value, device)
                records.append(RunRecord(
                    study="flow_matching_headroom_part_a", geometry="cifar10", arm=arm,
                    k=3, m=BATCH, draw=seed,
                    metrics={"loss": loss, "t": float(t_value), "pair": block,
                             "msd": props[block]["msd"],
                             "distinct_partners": props[block]["distinct_partners"],
                             "agreement_with_w2": props[block]["agreement_with_w2"]},
                    config={"stage": "part_a", "arm": arm, "seed": seed, "pair": block,
                            "t": float(t_value), "n_pairs": N, "batch": BATCH,
                            "checkpoint": str(_checkpoint(arm, seed)), "steps": CIFAR_STEPS,
                            "device": device, "commit": _commit()},
                    extra={}))
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    peak = {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    _write_state(out_dir, props, records, peak)


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="Part A cross-evaluated CFM loss")
    parser.add_argument("--tag", default="part_a")
    args = parser.parse_args(argv)
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(out_dir / "run.log")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x0, x1_test = _base(device)
    records: list[RunRecord] = []
    props: dict[str, dict[str, float]] = {}

    independent_columns = torch.randint(0, N, (N,), generator=torch.Generator(device=device).manual_seed(20261130),
                                         device=device)
    x1_independent = x1_test[independent_columns]

    x1_w2, columns_w2 = _w2(x0, x1_test)
    props["independent"] = _properties(x0, x1_independent, independent_columns, columns_w2)
    _write_state(out_dir, props, records, {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0})
    log.line("independent pairs ready")
    _evaluate_block(out_dir, "independent", {"x0": x0, "x1": x1_independent}, props, records, device)
    log.line("independent block written")

    props["w2"] = _properties(x0, x1_w2, columns_w2, columns_w2)
    _write_state(out_dir, props, records, {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0})
    log.line("w2 pairs ready")
    _evaluate_block(out_dir, "w2", {"x0": x0, "x1": x1_w2}, props, records, device)
    log.line("w2 block written")

    x1_sinkhorn, columns_sinkhorn = _sinkhorn(x0, x1_test, columns_w2)
    props["sinkhorn"] = _properties(x0, x1_sinkhorn, columns_sinkhorn, columns_w2)
    _write_state(out_dir, props, records, {"peak_allocated_gib": 0.0, "peak_reserved_gib": 0.0})
    log.line("sinkhorn pairs ready")
    _evaluate_block(out_dir, "sinkhorn", {"x0": x0, "x1": x1_sinkhorn}, props, records, device,
                    only=("w2_sinkhorn",))
    log.line("sinkhorn block written")

    reflow_x0, reflow_x1 = _reflow(device)
    props["reflow"] = _properties(reflow_x0, reflow_x1, torch.arange(N, device=device), None)
    _write_state(out_dir, props, records, {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                                           "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})
    log.line("reflow pairs ready")
    _evaluate_block(out_dir, "reflow", {"x0": reflow_x0, "x1": reflow_x1}, props, records, device,
                    only=("reflow_ref",))
    log.line("reflow block written")
    peak = {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
    _write_state(out_dir, props, records, peak)
    log.line(f"part A done: {len(records)} records; peak allocated {peak['peak_allocated_gib']:.2f} GiB, "
             f"reserved {peak['peak_reserved_gib']:.2f} GiB")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
