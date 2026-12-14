"""
EN: **Turn the D=512 Swiss-roll diagnostic arms into CSV and report tables.**

    Reads `experiments/out/one_step/mean_flow_swiss_roll/diagnose_arms_D512.json` and writes:
    - `diagnose_arms_D512.csv`: one row per arm with every flat metric;
    - `diagnose_arms_D512_regions.csv`: one row per `(arm, region)` with the loss breakdown;
    - `diagnose_scale_D.csv`: the velocity-loss scale against the target's coordinate signal;
    - a Markdown summary on stdout.

    The script only reads a saved record. It never retrains and never invents a value.

CN: **把 D=512 Swiss-roll 诊断臂转成 CSV 和报告表格。** 读取
    `diagnose_arms_D512.json`，写出每臂一行的 CSV、每 `(臂, 区域)` 一行的区域 CSV，并在 stdout
    打印 Markdown 摘要。脚本只读取已保存记录，不重新训练、不虚构数值。

    PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.mean_flow_swiss_roll.analyse_arms
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flow_matching.config import DatasetSpec
from flow_matching.data import build_dataset

OUT: Path = Path("experiments/out/one_step/mean_flow_swiss_roll")
REGIONS: tuple[str, ...] = ("diag", "corner", "offdiag_t1", "mid", "t0")
DIMS: tuple[int, ...] = (2, 16, 512)


@dataclass(frozen=True)
class ScaleRow:
    """EN: one row of the loss-versus-signal table. CN: 损失-信号表的一行。"""

    dim: int
    prediction: str
    target_std: float
    final_loss: float
    rms_velocity_error: float
    error_over_signal: float
    relative_loss: float


def _load(path: Path) -> dict[str, dict[str, float]]:
    """EN: load and validate the flat arm record. CN: 读取并校验扁平的诊断臂记录。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"{path} must contain an object, got {type(raw).__name__}")
    payload: dict[str, dict[str, float]] = {}
    for arm, values in raw.items():
        if not isinstance(arm, str) or not isinstance(values, dict):
            raise TypeError(f"{path} has a non-object arm entry: {arm!r}")
        flat: dict[str, float] = {}
        for key, value in values.items():
            if not isinstance(key, str) or not isinstance(value, (int, float)):
                raise TypeError(f"{path} arm {arm!r} has a non-numeric field {key!r}")
            flat[key] = float(value)
        payload[arm] = flat
    return payload


def _write_arm_csv(payload: dict[str, dict[str, float]], path: Path) -> None:
    """EN: one row per arm, all flat metrics. CN: 每臂一行，包含全部扁平指标。"""
    fields = sorted({key for values in payload.values() for key in values})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", *fields])
        writer.writeheader()
        for arm, values in payload.items():
            writer.writerow({"arm": arm, **values})


def _write_region_csv(payload: dict[str, dict[str, float]], path: Path) -> None:
    """EN: one row per `(arm, region)`. CN: 每个 `(臂, 区域)` 一行。"""
    fields = ("mse", "rel_mse", "u_mse", "cos", "u_norm", "jvp_norm")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["arm", "region", *fields]
        )
        writer.writeheader()
        for arm, values in payload.items():
            for region in REGIONS:
                writer.writerow(
                    {
                        "arm": arm,
                        "region": region,
                        **{
                            field: values[f"region_{region}_{field}"]
                            for field in fields
                        },
                    }
                )


def _print_tables(payload: dict[str, dict[str, float]]) -> None:
    """EN: report-ready Markdown tables. CN: 可直接放进报告的 Markdown 表。"""
    print("### Arms\n")
    print(
        "| arm | steps | lr | offdiag | corner | energy EMA | residual EMA | windowed loss | corner coverage | corner rel MSE | corner cos |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm, values in payload.items():
        offdiag = (
            values["off_diagonal_prob"]
            if "off_diagonal_prob" in values
            else values.get("uniform_prob", float("nan"))
        )
        print(
            f"| {arm} | {values['steps']:.0f} | {values['lr']:.0e} | "
            f"{offdiag:.2f} | {values['corner_prob']:.2f} | "
            f"{values['energy_ema']:.5f} | {values['residual_ema']:.3e} | "
            f"{values['windowed_loss']:.5f} | {values['coverage_corner']:.2e} | "
            f"{values['region_corner_rel_mse']:.4f} | {values['region_corner_cos']:.4f} |"
        )
    print("\n### Region relative MSE\n")
    header = "| arm | " + " | ".join(REGIONS) + " |"
    print(header)
    print("| --- | " + " | ".join("---:" for _ in REGIONS) + " |")
    for arm, values in payload.items():
        cells = " | ".join(
            f"{values[f'region_{region}_rel_mse']:.4f}" for region in REGIONS
        )
        print(f"| {arm} | {cells} |")
    print("\n### Region cosine\n")
    print(header)
    print("| --- | " + " | ".join("---:" for _ in REGIONS) + " |")
    for arm, values in payload.items():
        cells = " | ".join(f"{values[f'region_{region}_cos']:.4f}" for region in REGIONS)
        print(f"| {arm} | {cells} |")


def _records() -> list[dict[str, object]]:
    """EN: read the study's `RunRecord` list. CN: 读取研究的 `RunRecord` 列表。"""
    path = OUT / "records.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    if not isinstance(rows, list):
        raise TypeError(f"{path} has a non-list 'records' field")
    return [dict(row) for row in rows if isinstance(row, dict)]


def _arm_record(records: list[dict[str, object]], dim: int, prediction: str) -> dict[str, object]:
    """EN: find one `(D, prediction)` record. CN: 找一个 `(D, 预测)` 记录。"""
    for record in records:
        if (
            str(record.get("geometry")) == f"swiss_roll_D{dim}"
            and str(record.get("arm")) == f"mean_flow_{prediction}"
        ):
            return record
    raise KeyError(f"missing record for D={dim}, prediction={prediction}")


def _scale_rows(records: list[dict[str, object]]) -> list[ScaleRow]:
    """EN: compare the velocity loss to the per-coordinate data signal. CN: 把速度损失与逐坐标数据信号比较。"""
    rows: list[ScaleRow] = []
    for dim in DIMS:
        dataset = build_dataset(
            DatasetSpec(kind="swiss_roll", dim=dim, n_train=4096, n_eval=4096, seed=0)
        )
        target = np.asarray(
            dataset.sample(4096, split="eval", rng=np.random.default_rng(1000)),
            dtype=np.float64,
        )
        std = float(target.std(axis=0).mean())
        for prediction in ("x", "u"):
            record = _arm_record(records, dim, prediction)
            metrics = record["metrics"]
            if not isinstance(metrics, dict):
                raise TypeError(f"record for D={dim}, {prediction} has no metrics object")
            loss = float(metrics["final_loss"])
            rms = float(np.sqrt(loss))
            rows.append(
                ScaleRow(
                    dim=dim,
                    prediction=prediction,
                    target_std=std,
                    final_loss=loss,
                    rms_velocity_error=rms,
                    error_over_signal=rms / std,
                    relative_loss=loss / (1.0 + std**2),
                )
            )
    return rows


def _write_scale_csv(rows: list[ScaleRow], path: Path) -> None:
    """EN: write the scale table. CN: 写出尺度表。"""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "dim",
                "prediction",
                "target_std_per_coordinate",
                "final_loss",
                "rms_velocity_error",
                "error_over_signal",
                "relative_loss",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.dim,
                    row.prediction,
                    row.target_std,
                    row.final_loss,
                    row.rms_velocity_error,
                    row.error_over_signal,
                    row.relative_loss,
                ]
            )


def _print_scale(rows: list[ScaleRow]) -> None:
    """EN: report-ready scale table. CN: 可直接放进报告的尺度表。"""
    print("\n### Loss scale versus data signal\n")
    print(
        "| D | prediction | target std / coordinate | final loss | RMS velocity error | error / signal | relative loss |"
    )
    print("| ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row.dim} | {row.prediction} | {row.target_std:.4f} | {row.final_loss:.5f} | "
            f"{row.rms_velocity_error:.4f} | {row.error_over_signal:.2f} | "
            f"{row.relative_loss:.4f} |"
        )


def main() -> int:
    """EN: entry point. CN: 入口。"""
    source = OUT / "diagnose_arms_D512.json"
    payload = _load(source)
    _write_arm_csv(payload, OUT / "diagnose_arms_D512.csv")
    _write_region_csv(payload, OUT / "diagnose_arms_D512_regions.csv")
    _print_tables(payload)
    scale_rows = _scale_rows(_records())
    _write_scale_csv(scale_rows, OUT / "diagnose_scale_D.csv")
    _print_scale(scale_rows)
    print(f"\nread {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
