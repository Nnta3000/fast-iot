"""
EN: **Task 0b: metric validity for E2/E3.** Recompute dispersion ratios, frequency-band variances, Bures-Wasserstein
    distances to the analytic Gaussian target covariance, and the E2/E3 tables on Bures and independent-removed W2.
    No training and no changes to the E2/E3 files.

CN: **Task 0b：E2/E3 指标有效性。** 重算离散度、频带方差、到解析高斯目标协方差的 Bures 距离，以及 Bures 与
    去掉 independent 后精确 W2 的 E2/E3 表。不训练，不改 E2/E3 文件。

    python -m experiments.studies.flow_matching_frequency.metric_validity
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiments.studies.flow_matching_frequency import toy

OUT = Path("experiments/out/flow_matching_frequency")
REPORT = Path("experiments/studies/flow_matching_frequency/E2_METRIC_VALIDITY.md")
INSTANCES = ("power64", "power256", "white64")
ARMS = [arm.name for arm in toy.ARMS]
NFE = 4


def _target_covariance(name: str) -> np.ndarray:
    """EN: exact covariance of the normalised generator (circular filter applied to a white field). CN: 归一化生成器的精确协方差。"""
    train, _, grid, beta = toy._make_data(name)
    scale = float(train.std())
    dimension = grid * grid
    if beta == 0.0:
        covariance = np.eye(dimension)
    else:
        k = np.fft.fftfreq(grid)
        radius = np.sqrt(k[None, :] ** 2 + k[:, None] ** 2)
        amplitude = (1.0 + (radius / (1.0 / grid)) ** 2) ** (-beta / 4.0)
        covariance = np.empty((dimension, dimension), dtype=np.float64)
        for index in range(dimension):
            basis = np.zeros((grid, grid), dtype=np.float64)
            basis.reshape(-1)[index] = 1.0
            covariance[:, index] = np.fft.ifft2(np.fft.fft2(basis) * amplitude).real.reshape(-1)
        covariance = 0.5 * (covariance + covariance.T)
    return covariance / (scale * scale)


def _target_band_power(name: str, grid: int) -> dict[str, float]:
    """EN: target FFT power by radial band from 20,000 independent draws. CN: 20,000 独立样本的目标频带功率。"""
    samples = toy._make_data(name)[0][:20_000].reshape(-1, grid, grid)
    power = (np.abs(np.fft.fft2(samples)) ** 2).mean(axis=0)
    return _band_power(power)


def _band_power(power: np.ndarray) -> dict[str, float]:
    """EN: mean power in low/mid/high radial bands. CN: 低/中/高径向频带平均功率。"""
    grid = power.shape[0]
    k = np.fft.fftfreq(grid)
    radius = np.sqrt(k[None, :] ** 2 + k[:, None] ** 2)
    maximum = float(radius.max())
    low = radius <= maximum / 3.0
    high = radius >= 2.0 * maximum / 3.0
    mid = ~(low | high)
    return {"low": float(power[low].mean()), "mid": float(power[mid].mean()),
            "high": float(power[high].mean())}


def _bures(samples: np.ndarray, target_cov: np.ndarray) -> float:
    """EN: Bures-Wasserstein distance between the Gaussian fit and N(0,target_cov). CN: 高斯拟合与目标协方差的 Bures 距离。"""
    mean = samples.mean(axis=0)
    covariance = np.cov(samples, rowvar=False, bias=True)
    values, vectors = np.linalg.eigh(target_cov)
    root = (vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T
    middle = root @ covariance @ root
    middle_values = np.linalg.eigvalsh(0.5 * (middle + middle.T))
    bures2 = float(mean @ mean + np.trace(covariance) + np.trace(target_cov)
                   - 2.0 * np.sqrt(np.clip(middle_values, 0.0, None)).sum())
    return math.sqrt(max(bures2, 0.0))


def _dispersion(samples: np.ndarray, target_cov: np.ndarray) -> float:
    """EN: trace(cov_generated)/trace(cov_target). CN: 生成/目标协方差迹比。"""
    covariance = np.cov(samples, rowvar=False, bias=True)
    return float(np.trace(covariance) / np.trace(target_cov))


def _band_ratios(samples: np.ndarray, name: str, grid: int) -> dict[str, float]:
    """EN: generated/target FFT power by band. CN: 生成/目标频带功率比。"""
    power = (np.abs(np.fft.fft2(samples.reshape(-1, grid, grid))) ** 2).mean(axis=0)
    generated = _band_power(power)
    target = _target_band_power(name, grid)
    return {band: generated[band] / target[band] for band in ("low", "mid", "high")}


def main() -> int:
    """EN: entry point. CN: 入口。"""
    records: dict[tuple[str, str, int], dict[str, object]] = {}
    for path in sorted((OUT / "runs").glob("*/done.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = payload["config"]
        records[(config["dataset"], config["arm"], int(config["seed"]))] = payload
    rows: list[dict[str, object]] = []
    for name in INSTANCES:
        target_cov = _target_covariance(name)
        _, _, grid, _ = toy._make_data(name)
        for arm in ARMS:
            for seed in range(5):
                payload = records[(name, arm, seed)]
                samples = np.load(OUT / "runs" / f"{name}_{arm}_s{seed}" / "samples.npz")[f"nfe{NFE}"]
                row = next(item for item in payload["rows"] if int(item["nfe"]) == NFE)
                band = _band_ratios(samples, name, grid)
                rows.append({"dataset": name, "arm": arm, "seed": seed, "n": len(samples),
                             "dispersion": _dispersion(samples, target_cov),
                             "bures": _bures(samples, target_cov),
                             "exact_w2": row["exact_w2"], "sliced_w2": row["sliced_w2"],
                             "low": band["low"], "mid": band["mid"], "high": band["high"],
                             "d1": payload["metrics"]["d1"], "d2": payload["metrics"]["d2"],
                             "transport_cost": payload["metrics"]["transport_cost"]})
    csv_path = OUT / "metric_validity.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# E2/E3 metric validity (Task 0b)", "",
             "All values at NFE 4. Generated files hold 512 samples; target covariance is analytic. For d=256, "
             "n=512 < 5d, so the largest available n is used. `wide` = fitted Gaussian vs N(0,target covariance).",
             "", "## Dispersion and Bures by instance/arm", "",
             "| instance | arm | dispersion | Bures | exact W2 | low band | high band |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in INSTANCES:
        for arm in ARMS:
            subset = [row for row in rows if row["dataset"] == name and row["arm"] == arm]
            lines.append(f"| {name} | {arm} | {np.mean([r['dispersion'] for r in subset]):.3f} | "
                         f"{np.mean([r['bures'] for r in subset]):.3f} | {np.mean([r['exact_w2'] for r in subset]):.3f} | "
                         f"{np.mean([r['low'] for r in subset]):.3f} | {np.mean([r['high'] for r in subset]):.3f} |")
    lines += ["", "## E2 table on Bures", "", "| instance | arm | Bures | vs pixel |", "| --- | --- | ---: | ---: |"]
    for name in INSTANCES:
        base = np.mean([r["bures"] for r in rows if r["dataset"] == name and r["arm"] == "pixel_w2_256"])
        for arm in ("lowpass_c1_256", "lowpass_c2_256", "highpass_256", "random_256", "whitened_256"):
            value = np.mean([r["bures"] for r in rows if r["dataset"] == name and r["arm"] == arm])
            lines.append(f"| {name} | {arm} | {value:.3f} | {base - value:+.3f} |")
    lines += ["", "## E3 rank correlations", "", "| instance | diagnostic | all 15 | without independent (14) |", "| --- | --- | ---: | ---: |"]
    for name in INSTANCES:
        for key in ("d1", "d2", "transport_cost"):
            all_arms = [arm for arm in ARMS if any(r["dataset"] == name and r["arm"] == arm for r in rows)]
            no_ind = [arm for arm in all_arms if arm != "independent"]
            for metric in ("exact_w2", "bures"):
                values = [np.mean([r[key] for r in rows if r["dataset"] == name and r["arm"] == arm]) for arm in all_arms]
                quality = [np.mean([r[metric] for r in rows if r["dataset"] == name and r["arm"] == arm]) for arm in all_arms]
                values2 = [np.mean([r[key] for r in rows if r["dataset"] == name and r["arm"] == arm]) for arm in no_ind]
                quality2 = [np.mean([r[metric] for r in rows if r["dataset"] == name and r["arm"] == arm]) for arm in no_ind]
                lines.append(f"| {name} | {key}/{metric} | {spearmanr(values, quality).statistic:+.3f} | "
                             f"{spearmanr(values2, quality2).statistic:+.3f} |")
    lines += ["", "## Dispersion check", ""]
    for name in INSTANCES:
        for arm in ("independent", "pixel_w2_256"):
            subset = [r for r in rows if r["dataset"] == name and r["arm"] == arm]
            lines.append(f"- {name} {arm}: dispersion {np.mean([r['dispersion'] for r in subset]):.3f}, "
                         f"exact W2 {np.mean([r['exact_w2'] for r in subset]):.3f}, Bures {np.mean([r['bures'] for r in subset]):.3f}")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {csv_path} and {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
