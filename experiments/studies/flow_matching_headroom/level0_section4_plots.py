"""
EN: **Section 4 sample grids.** One figure per instance (seed 0): every arm that has a checkpoint, by NFE
    1, 2, 4, 8, 32, with the real target behind the generated cloud. Reads saved checkpoints only; CPU.
    Use `--arms` to draw a subset; by default every arm with a checkpoint is drawn.

CN: **Section 4 样本网格。** 每个实例一张图（seed 0）：所有有 checkpoint 的臂 × NFE 1/2/4/8/32，背景为真实目标。
    只读 checkpoint，CPU 运行。`--arms` 可选子集；默认画所有有 checkpoint 的臂。

    python -m experiments.studies.flow_matching_headroom.level0_section4_plots
    python -m experiments.studies.flow_matching_headroom.level0_section4_plots --arms w2_pool mac_full \\
        learned_cost_maha_128_p1e-2 learned_cost_maha_control_128_p1e-2
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from experiments.studies.flow_matching.run import VelocityMLP, _rollout  # noqa: E402
from experiments.studies.flow_matching_headroom.level0_gate import TARGETS, WIDTHS, target  # noqa: E402
from experiments.studies.flow_matching_headroom.level0_section4 import ARMS  # noqa: E402

OUT = Path("experiments/out/flow_matching_headroom/level0_section4")
GATE = Path("experiments/out/flow_matching_headroom/level0_gate")
FIGURES = OUT / "figures"
METADATA = FIGURES / "metadata"
SEED = 0
POINTS = 1024
NFE = (1, 2, 4, 8, 32)
DEFAULT_ARMS = tuple(spec.name for spec in ARMS)


def _model(name: str, width: int, arm: str) -> VelocityMLP:
    """EN: load one arm's evaluation EMA. CN: 载入一个臂的评估 EMA。"""
    if arm in ("independent", "w2", "w2_pool"):
        path = GATE / "runs" / f"{name}_w{width}_s{SEED}_{arm}" / "state.pt"
    else:
        path = OUT / "runs" / f"{name}_w{width}_s{SEED}_{arm}" / "state.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = VelocityMLP(dim=2, hidden=int(width))
    model.load_state_dict(payload["ema"])
    model.eval()
    return model


def _figure(name: str, width: int, names: tuple[str, ...]) -> None:
    """EN: draw and write one contact sheet for the arms that have a checkpoint. CN: 为有 checkpoint 的臂画拼图。"""
    real = target(name, POINTS, 30001 + SEED)
    height = max(4.5, 1.55 * len(names) + 2.0)
    fig, axes = plt.subplots(len(names), len(NFE), figsize=(10.0, height), sharex=True, sharey=True)
    rows: list[tuple[object, ...]] = []
    for row, arm in enumerate(names):
        model = _model(name, width, arm)
        for column, nfe in enumerate(NFE):
            samples, _ = _rollout(model, nfe=int(nfe), sampler="euler", device="cpu", seed=SEED + 1, points=POINTS)
            ax = axes[row, column]
            ax.scatter(real[:, 0], real[:, 1], s=1.5, color="#b8b8b8", alpha=0.45, linewidths=0)
            ax.scatter(samples[:, 0], samples[:, 1], s=1.5, color="#c04060", alpha=0.75, linewidths=0)
            ax.set_xlim(-2.8, 2.8)
            ax.set_ylim(-2.8, 2.8)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"NFE {nfe}", fontsize=8)
            if column == 0:
                ax.set_ylabel(f"{arm}\ny", fontsize=7)
            if row == len(names) - 1:
                ax.set_xlabel("x", fontsize=7)
            rows.extend((name, width, arm, SEED, int(nfe), float(x), float(y), "real") for x, y in real)
            rows.extend((name, width, arm, SEED, int(nfe), float(x), float(y), "generated") for x, y in samples)
        del model
    fig.suptitle("Level 0 Section 4 sample clouds", fontsize=11)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color="#b8b8b8", label="real target"),
               plt.Line2D([], [], marker="o", linestyle="", color="#c04060", label="generated")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.015, 1, 0.975))
    FIGURES.mkdir(parents=True, exist_ok=True)
    METADATA.mkdir(parents=True, exist_ok=True)
    stem = f"Level0Section4_{name}_w{width}"
    image = FIGURES / f"{stem}.png"
    fig.savefig(image, dpi=150, facecolor="white")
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
        f"Rows: the {len(names)} requested Section 4 arms with a checkpoint, in `level0_section4.ARMS` order. "
        "Columns: Euler NFE 1, 2, 4, 8, 32.\n"
        "Grey: 1,024 fixed real target points. Red: 1,024 generated points from fixed noise.\n"
        "Axes: x and y in target coordinates, limits -2.8 to 2.8. No takeaway is encoded in the caption.\n\n"
        f"Source: `{OUT}/runs/` and gate checkpoints under `{GATE}/runs/`; one row per plotted point in `{csv_path}`.\n",
        encoding="utf-8")
    print(f"wrote {image}, {csv_path}, {caption}")


def _available(name: str, width: int, names: tuple[str, ...]) -> tuple[str, ...]:
    """EN: the requested arms that have a checkpoint. CN: 有 checkpoint 的请求臂。"""
    available = []
    for arm in names:
        base = GATE if arm in ("independent", "w2", "w2_pool") else OUT
        if (base / "runs" / f"{name}_w{width}_s{SEED}_{arm}" / "state.pt").exists():
            available.append(arm)
    return tuple(available)


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="Section 4 sample grids")
    parser.add_argument("--arms", nargs="+", default=None,
                        help="subset of arm names; default: every arm with a checkpoint")
    args = parser.parse_args(argv)
    requested = DEFAULT_ARMS if args.arms is None else tuple(arm for arm in DEFAULT_ARMS if arm in set(args.arms))
    unknown = set(args.arms or ()) - set(DEFAULT_ARMS)
    if unknown:
        raise ValueError(f"unknown arms: {sorted(unknown)}")
    for name in TARGETS:
        for width in WIDTHS:
            names = _available(name, width, requested)
            if not names:
                print(f"skip {name} w{width}: no checkpoints for the requested arms")
                continue
            if len(names) < len(requested):
                print(f"{name} w{width}: drawing {len(names)}/{len(requested)} requested arms with checkpoints")
            _figure(name, width, names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
