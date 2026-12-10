"""
EN: **Level 0 gate sample grids.** One figure per target and width at seed 0: four arms by four NFE values,
    with the real target behind the generated cloud. Reads saved checkpoints; no training, CPU only.

CN: **Level 0 gate 样本网格。** 每个 target 与 width 一张图（seed 0）：四臂 × 四个 NFE，背景是真实目标。
    只读 checkpoint，不训练，CPU 运行。

    python -m experiments.studies.flow_matching.headroom.level0_plots
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from experiments.studies.flow_matching.coupling.run import VelocityMLP, _rollout  # noqa: E402
from experiments.studies.flow_matching.headroom.level0_gate import NFE_GRID, TARGETS, WIDTHS, target  # noqa: E402

OUT = Path("experiments/out/flow_matching_headroom/level0_gate")
FIGURES = OUT / "figures"
METADATA = FIGURES / "metadata"
ARMS = ("independent", "w2", "w2_pool", "reflow")
SEED = 0
POINTS = 1024


def _model(name: str, width: int, arm: str) -> VelocityMLP:
    """EN: load the saved EMA model for one gate run. CN: 载入一次 gate 运行的 EMA 模型。"""
    path = OUT / "runs" / f"{name}_w{width}_s{SEED}_{arm}" / "state.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = VelocityMLP(dim=2, hidden=int(width))
    model.load_state_dict(payload["ema"])
    model.eval()
    return model


def _figure(name: str, width: int) -> tuple[Path, Path, Path]:
    """EN: draw the 4x4 contact sheet, write caption + CSV. CN: 画 4x4 拼图并写 caption 与 CSV。"""
    real = target(name, POINTS, 30001 + SEED)
    fig, axes = plt.subplots(len(ARMS), len(NFE_GRID), figsize=(8.2, 8.0), sharex=True, sharey=True)
    rows: list[tuple[object, ...]] = []
    for row, arm in enumerate(ARMS):
        model = _model(name, width, arm)
        for column, nfe in enumerate(NFE_GRID):
            samples, _ = _rollout(model, nfe=int(nfe), sampler="euler", device="cpu", seed=SEED + 1, points=POINTS)
            ax = axes[row, column]
            ax.scatter(real[:, 0], real[:, 1], s=2.0, color="#b8b8b8", alpha=0.5, linewidths=0)
            ax.scatter(samples[:, 0], samples[:, 1], s=2.0, color="#c04060", alpha=0.75, linewidths=0)
            ax.set_xlim(-2.8, 2.8)
            ax.set_ylim(-2.8, 2.8)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"NFE {nfe}", fontsize=9)
            if column == 0:
                ax.set_ylabel(f"{arm}\ny", fontsize=8)
            if row == len(ARMS) - 1:
                ax.set_xlabel("x", fontsize=8)
            for x, y in real:
                rows.append((name, width, arm, SEED, int(nfe), float(x), float(y), "real"))
            for x, y in samples:
                rows.append((name, width, arm, SEED, int(nfe), float(x), float(y), "generated"))
        del model
    fig.suptitle("Level 0 gate sample clouds", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color="#b8b8b8", label="real target"),
               plt.Line2D([], [], marker="o", linestyle="", color="#c04060", label="generated")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    FIGURES.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    stem = f"Level0Gate_{name}_w{width}"
    image = FIGURES / f"{stem}.png"
    fig.savefig(image, dpi=180, facecolor="white")
    plt.close(fig)
    csv_path = METADATA / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "width", "arm", "seed", "nfe", "x", "y", "kind"])
        writer.writerows(rows)
    caption = METADATA / f"{stem}.caption.md"
    caption.write_text(
        f"# {stem}\n\n"
        f"Target: `{name}`; width: {width}; seed: {SEED}; steps: 10,000; batch: 256; EMA evaluation weights.\n\n"
        "Rows: arms (`independent`, `w2`, `w2_pool`, `reflow`). Columns: Euler NFE 1, 2, 4, 8.\n"
        "Grey: 1,024 fixed real target points. Red: 1,024 generated points from fixed noise.\n"
        "Axes: x and y in target coordinates, limits -2.8 to 2.8. No takeaway is encoded in the caption.\n\n"
        f"Source: `{OUT}/runs/`; one row per plotted point in `{csv_path}`.\n",
        encoding="utf-8")
    print(f"wrote {image}, {csv_path}, {caption}")
    return image, csv_path, caption


def main() -> int:
    """EN: entry point. CN: 入口。"""
    for name in TARGETS:
        for width in WIDTHS:
            missing = [arm for arm in ARMS if not (OUT / "runs" / f"{name}_w{width}_s{SEED}_{arm}" / "state.pt").exists()]
            if missing:
                print(f"skip {name} w{width}: missing {missing}")
                continue
            _figure(name, width)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
