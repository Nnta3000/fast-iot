"""
EN: **Summarise the MNIST grid records across seeds.**

    Reads `records.json` from the study output directory and prints a Markdown table with
    per-arm mean/std of RBF MMD and identity-pixel FID over the seeds present.

CN: **跨 seed 汇总 MNIST 网格记录。** 读取研究输出目录中的 `records.json`，打印逐臂 RBF MMD
    与恒等像素 FID 的跨 seed 均值/标准差 Markdown 表。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mnist_grid.analyse
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

OUT: Path = Path("experiments/out/one_step/mnist_grid")
ARM_NAMES: tuple[str, ...] = (
    "Drift",
    "pMF",
    "MeanFlowDrift",
    "IntermediateDrift",
    "IntermediateMultiDrift",
    "pMF+Drift",
    "pMF+IntermediateDrift",
    "pMF+IntermediateMultiDrift",
)


@dataclass(frozen=True)
class Row:
    """One arm/seed record."""

    arm: str
    seed: int
    mmd_ema: float
    mmd_raw: float
    mmd_floor: float
    fid_ema: float
    fid_raw: float
    fid_floor: float
    seconds: float


def _number(value: object, *, name: str) -> float:
    """EN: validate a JSON number. CN: 校验 JSON 数值。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    return float(value)


def _load(path: Path) -> list[Row]:
    """EN: load records. CN: 读取记录。"""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain an object")
    rows = payload.get("records")
    if not isinstance(rows, list):
        raise TypeError(f"{path} has no records list")
    result: list[Row] = []
    for entry in rows:
        if not isinstance(entry, dict):
            raise TypeError(f"{path} has a non-object record")
        arm = entry.get("arm")
        draw = entry.get("draw")
        metrics = entry.get("metrics")
        if not isinstance(arm, str) or not isinstance(draw, int) or not isinstance(metrics, dict):
            raise TypeError(f"{path} has a malformed record")
        result.append(
            Row(
                arm=arm,
                seed=draw,
                mmd_ema=_number(metrics.get("mmd_ema"), name=f"{arm}.mmd_ema"),
                mmd_raw=_number(metrics.get("mmd_raw"), name=f"{arm}.mmd_raw"),
                mmd_floor=_number(metrics.get("mmd_floor"), name=f"{arm}.mmd_floor"),
                fid_ema=_number(metrics.get("pixel_fid_ema"), name=f"{arm}.pixel_fid_ema"),
                fid_raw=_number(metrics.get("pixel_fid_raw"), name=f"{arm}.pixel_fid_raw"),
                fid_floor=_number(
                    metrics.get("pixel_fid_floor"), name=f"{arm}.pixel_fid_floor"
                ),
                seconds=_number(metrics.get("train_seconds"), name=f"{arm}.train_seconds"),
            )
        )
    return result


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    path = args.out / "records.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run the grid first")
    rows = _load(path)
    present = [arm for arm in ARM_NAMES if any(row.arm == arm for row in rows)]
    seeds = sorted({row.seed for row in rows})
    print(f"seeds: {seeds}")
    print(
        "| arm | seeds | MMD EMA mean±std | MMD raw mean±std | pixel FID EMA mean±std | "
        "pixel FID raw mean±std | MMD floor | FID floor | train s max |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in present:
        arm_rows = sorted((row for row in rows if row.arm == arm), key=lambda row: row.seed)
        mmd = np.asarray([row.mmd_ema for row in arm_rows], dtype=np.float64)
        mmd_raw = np.asarray([row.mmd_raw for row in arm_rows], dtype=np.float64)
        fid = np.asarray([row.fid_ema for row in arm_rows], dtype=np.float64)
        fid_raw = np.asarray([row.fid_raw for row in arm_rows], dtype=np.float64)
        mmd_floor = float(np.mean([row.mmd_floor for row in arm_rows]))
        fid_floor = float(np.mean([row.fid_floor for row in arm_rows]))
        seconds = max(row.seconds for row in arm_rows)
        print(
            f"| {arm} | {len(arm_rows)} | {mmd.mean():.5f}±{mmd.std():.5f} | "
            f"{mmd_raw.mean():.5f}±{mmd_raw.std():.5f} | "
            f"{fid.mean():.2f}±{fid.std():.2f} | {fid_raw.mean():.2f}±{fid_raw.std():.2f} | "
            f"{mmd_floor:.5f} | {fid_floor:.2f} | {seconds:.1f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
