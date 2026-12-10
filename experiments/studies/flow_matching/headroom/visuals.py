"""
EN: **Visuals for the coupling-headroom toys: the plans, and the clouds moving.**

    Two things the tables cannot show:

    1. **The plan.** For one fixed noise set and one fixed data set, draw the pairings that each arm would use:
       `independent` (random partner), `w2_mb` (exact OT inside the batch) and `global_ot` (exact OT over the whole
       set). The plans are **not stored** by training (they are recomputed every step), so they are recomputed here
       from the same code path and labelled as such. Annotations: crossings (segment intersections), mean squared
       displacement, and the relative cost gap against the global pairing.

    2. **The motion.** Roll one trained flow out from a fixed noise set, recording the cloud at every Euler step,
       and write a GIF. This is what "the arrows cross" means: with a bad pairing the field has to bend, and at one
       step the cloud lands between modes.

    Run:
        python -m experiments.studies.flow_matching.headroom.visuals --mode plans
        python -m experiments.studies.flow_matching.headroom.visuals --mode animate --nfe 10
        python -m experiments.studies.flow_matching.headroom.visuals --mode train-independent

CN: **耦合 headroom 玩具的可视化：方案与云的运动。** 方案（配对）不会被训练保存，此处用同一代码路径重算并注明；
    运动图记录每个 Euler 步的云并写成 GIF。

    python -m experiments.studies.flow_matching.headroom.visuals --mode plans
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import ot
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from experiments.studies.flow_matching.coupling.data import dataset  # noqa: E402
from experiments.studies.flow_matching.coupling.run import VelocityMLP, _train  # noqa: E402
from experiments.studies.flow_matching.headroom.common import checkpoint_path  # noqa: E402

OUT = Path("experiments/out/flow_matching_headroom/visuals")
POOL = 256
GLOBAL = 1024
NOISE = 600
PALETTE = {"independent": "#c04060", "w2_mb": "#ff8020", "global_ot": "#4060c0",
           "mac_full": "#c04060", "teacher_routed_ot": "#4060c0", "reflow_ref": "#60c0e0"}
CENTRES = np.array([[2.0 * np.cos(k * np.pi / 4), 2.0 * np.sin(k * np.pi / 4)] for k in range(8)])


def _plan(noise: np.ndarray, data: np.ndarray) -> np.ndarray:
    """EN: exact OT partner index for each noise point. CN: 每个噪声点的精确 OT 伙伴下标。"""
    cost = ((noise[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    mass = np.full(len(noise), 1.0 / len(noise))
    plan = ot.emd(mass, mass, cost)
    return plan.argmax(axis=1)


def _crossings(noise: np.ndarray, partner: np.ndarray) -> int:
    """EN: number of properly intersecting segments (brute force; 256 points makes this cheap). CN: 相交线段对数（暴力）。"""
    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    count = 0
    for i in range(len(noise)):
        a_i, b_i = noise[i], partner[i]
        for j in range(i + 1, len(noise)):
            a_j, b_j = noise[j], partner[j]
            d1, d2 = orient(a_i, b_i, a_j), orient(a_i, b_i, b_j)
            d3, d4 = orient(a_j, b_j, a_i), orient(a_j, b_j, b_i)
            if d1 * d2 < 0 and d3 * d4 < 0:
                count += 1
    return count


def plans(seed: int = 7) -> Path:
    """EN: draw the three pairings on the same noise and data points. CN: 在同一批噪声与数据点上画三种配对。"""
    rng = np.random.default_rng(seed)
    data = dataset("eight_gaussians", GLOBAL, 20260101)          # the whole set, for the global plan
    noise = rng.normal(size=(GLOBAL, 2))
    show = rng.choice(GLOBAL, size=POOL, replace=False)          # the points actually drawn
    subset = rng.choice(GLOBAL, size=POOL, replace=False)        # data the local plan may use
    noise_show, data_local = noise[show], data[subset]

    global_all = _plan(noise, data)                              # exact OT over the whole set
    global_partner = global_all[show]
    local_partner = _plan(noise_show, data_local)
    independent = rng.integers(0, GLOBAL, size=POOL)

    arms = (("independent", data[independent]), ("w2_mb", data_local[local_partner]),
            ("global_ot", data[global_partner]))
    cost_global = ((data[global_partner] - noise_show) ** 2).sum(1).mean()
    cost_local = ((data_local[local_partner] - noise_show) ** 2).sum(1).mean()
    gap = float(cost_local / cost_global - 1.0)

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharex=True, sharey=True)
    for ax, (arm, partner) in zip(axes, arms):
        ax.scatter(data[:, 0], data[:, 1], s=4, color="#c8c8e4", label="data", zorder=1)
        for i in range(POOL):
            ax.plot([noise_show[i, 0], partner[i, 0]], [noise_show[i, 1], partner[i, 1]],
                    color=PALETTE[arm], lw=0.35, alpha=0.55, zorder=2)
        ax.scatter(noise_show[:, 0], noise_show[:, 1], s=5, color="#202020", label="noise", zorder=3)
        msd = float(((partner - noise_show) ** 2).sum(1).mean())
        ax.set_title(f"{arm}\ncrossings {_crossings(noise_show, partner)}   mean |x1-x0|² = {msd:.2f}",
                     fontsize=9)
        ax.set_aspect("equal")
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-3.6, 3.6)
        ax.tick_params(length=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(loc="upper left", fontsize=7)
    fig.suptitle(f"The pairing is the only thing that changes  (recomputed for display: {POOL} of {GLOBAL} noise "
                 f"points; the local arm sees only {POOL} of {GLOBAL} data points)", fontsize=10)
    fig.text(0.01, 0.01, f"batch-OT cost excess over the global pairing on the same noise points: {gap * 100:.1f} %",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = OUT / "plans_eight_gaussians.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    return path


def _rollout_frames(model: VelocityMLP, *, nfe: int, device: str, seed: int, points: int = NOISE) -> np.ndarray:
    """EN: Euler rollout keeping every intermediate cloud, shape (nfe+1, points, dim). CN: 保留每一层云的 Euler 轨迹。"""
    generator = torch.Generator(device=device).manual_seed(int(seed))
    x = torch.randn(points, model.dim, generator=generator, device=device)
    frames = [x.detach().cpu().numpy()]
    with torch.no_grad():
        for step in range(int(nfe)):
            t = torch.full((points, 1), step / float(nfe), device=device)
            x = x + model(x, t) / float(nfe)
            frames.append(x.detach().cpu().numpy())
    return np.stack(frames)


def _gif(frames: np.ndarray, path: Path, *, title: str, limits: float = 3.4, hold: int = 6) -> None:
    """EN: one PNG frame per cloud, assembled into a GIF with a hold on the last frame. CN: 每层云一帧，末帧停留后合成 GIF。"""
    images = []
    colours = PALETTE.get(title.split()[0], "#c04060")
    for index, cloud in enumerate(frames):
        fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=110)
        ax.scatter(CENTRES[:, 0], CENTRES[:, 1], s=90, facecolors="none", edgecolors="#d0d0d0", linewidths=0.8)
        ax.scatter(cloud[:, 0], cloud[:, 1], s=4, color=colours, alpha=0.85)
        ax.set_xlim(-limits, limits)
        ax.set_ylim(-limits, limits)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{title}   t = {index / max(1, len(frames) - 1):.2f}", fontsize=8)
        fig.tight_layout(pad=0.3)
        fig.canvas.draw()
        buffer = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        # CN: 转成不透明 RGB，且保存时不做帧间优化——否则 GIF 会用透明色表示"未变的像素"，
        #     播放器里就出现棋盘格与闪烁。
        # EN: opaque RGB, and no inter-frame optimisation on save: otherwise GIF encodes unchanged pixels as
        #     transparent, which shows up as a checkerboard and flicker in viewers.
        images.append(Image.fromarray(np.ascontiguousarray(buffer)).convert("RGB"))
        plt.close(fig)
    images += [images[-1]] * hold
    images[0].save(path, save_all=True, append_images=images[1:], duration=140, loop=0,
                   optimize=False, disposal=2)


def animate(nfe: int = 10, seed: int = 0) -> list[Path]:
    """EN: animate every arm that has a checkpoint for 8 Gaussians. CN: 对八高斯目标上所有有 checkpoint 的臂做动画。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path("experiments/out/flow_matching_headroom")
    arms: list[tuple[str, Path]] = [
        ("independent", checkpoint_path(root / "stage0_independent", "eight_gaussians", "independent", seed, 10000)),
        ("mac_full", checkpoint_path(root / "stage0_mac", "eight_gaussians", "mac_full", seed, 10000)),
        ("teacher_routed_ot", checkpoint_path(root / "stage0_teacher", "eight_gaussians", "teacher_routed_ot", seed, 10000)),
        ("reflow_ref", checkpoint_path(root / "stage0_reflow", "eight_gaussians", "reflow_ref", seed, 10000)),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, path in arms:
        if not path.is_file():
            print(f"skip {name}: no checkpoint at {path}")
            continue
        saved = torch.load(path, map_location=device, weights_only=False)
        model = VelocityMLP(dim=int(saved["dim"])).to(device)
        model.load_state_dict(saved["state"])
        model.eval()
        frames = _rollout_frames(model, nfe=nfe, device=device, seed=seed)
        target = OUT / f"flow_{name}_nfe{nfe}_seed{seed}.gif"
        _gif(frames, target, title=f"{name}  NFE {nfe}")
        written.append(target)
        print(f"wrote {target} ({frames.shape[0]} frames)")
        del model
    return written


def sheet(nfe: int = 10, seed: int = 0) -> Path:
    """EN: static contact sheet: start / middle / end of the rollout, one row per arm. CN: 静态拼图：起点/中点/终点，每臂一行。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path("experiments/out/flow_matching_headroom")
    arms = [
        ("independent", checkpoint_path(root / "stage0_independent", "eight_gaussians", "independent", seed, 10000)),
        ("mac_full", checkpoint_path(root / "stage0_mac", "eight_gaussians", "mac_full", seed, 10000)),
        ("teacher_routed_ot", checkpoint_path(root / "stage0_teacher", "eight_gaussians", "teacher_routed_ot", seed, 10000)),
        ("reflow_ref", checkpoint_path(root / "stage0_reflow", "eight_gaussians", "reflow_ref", seed, 10000)),
    ]
    columns = (0, nfe // 2, nfe)
    fig, axes = plt.subplots(len(arms), len(columns), figsize=(7.6, 9.4), sharex=True, sharey=True)
    for row, (name, path) in enumerate(arms):
        saved = torch.load(path, map_location=device, weights_only=False)
        model = VelocityMLP(dim=int(saved["dim"])).to(device)
        model.load_state_dict(saved["state"])
        model.eval()
        frames = _rollout_frames(model, nfe=nfe, device=device, seed=seed)
        for slot, (column, frame) in enumerate(zip(columns, frames[list(columns)])):
            ax = axes[row, slot]
            if row == 0:
                ax.set_title(f"t = {column / nfe:.1f}", fontsize=9)
            ax.scatter(CENTRES[:, 0], CENTRES[:, 1], s=60, facecolors="none", edgecolors="#d0d0d0", linewidths=0.7)
            ax.scatter(frame[:, 0], frame[:, 1], s=3.5, color=PALETTE[name], alpha=0.85)
            ax.set_xlim(-3.4, 3.4)
            ax.set_ylim(-3.4, 3.4)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if slot == 0:
                ax.set_ylabel(name, fontsize=8)
        del model
    fig.suptitle(f"Euler rollout at NFE {nfe}, the same noise seed for every arm", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path_out = OUT / "rollout_sheet_eight_gaussians.png"
    fig.savefig(path_out, dpi=180, facecolor="white")
    plt.close(fig)
    return path_out


def train_independent(steps: int = 10000, seed: int = 0) -> Path:
    """EN: train the `independent` arm so the animation has the bad-pairing contrast. CN: 训练 independent 臂，给动画提供坏配对的对照。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = dataset("eight_gaussians", 8192, 0)
    root = Path("experiments/out/flow_matching_headroom")
    path = checkpoint_path(root / "stage0_independent", "eight_gaussians", "independent", seed, steps)
    path.parent.mkdir(parents=True, exist_ok=True)
    model, seconds = _train("eight_gaussians", "independent", 0, seed, steps, data, None, device, path)  # type: ignore[arg-type]
    print(f"trained independent s{seed} {steps} steps in {seconds:.1f}s -> {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    """EN: entry point. CN: 入口。"""
    parser = argparse.ArgumentParser(description="plans and animations for the coupling-headroom toys")
    parser.add_argument("--mode", choices=("plans", "animate", "sheet", "train-independent"), required=True)
    parser.add_argument("--nfe", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.mode == "plans":
        print(plans())
    elif args.mode == "animate":
        animate(nfe=int(args.nfe), seed=int(args.seed))
    elif args.mode == "sheet":
        print(sheet(nfe=int(args.nfe), seed=int(args.seed)))
    else:
        train_independent(steps=int(args.steps), seed=int(args.seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
