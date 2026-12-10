"""
EN: **Deliberately different couplings, trained with the same CFM objective.**

    The headroom arms (`teacher_routed_ot`, `reflow_ref`, `mac_full`) end up close to minibatch OT, so their rollouts
    look alike. This script trains the same flow on couplings that are *structurally* different, to show what the
    pairing actually decides:

    | variant | pairing | what it should do |
    | --- | --- | --- |
    | `independent` | random partner | unstructured crossing; the bad baseline |
    | `w2` | exact OT inside each 256 batch | the strong baseline |
    | `mode_rotate` | noise sector k → data mode k+1 (45° twist) | every arrow is turned, no random crossing |
    | `mode_opposite` | noise sector k → data mode k+4 (through the origin) | all arrows cross the centre |

    Same model, optimiser, batch and 10 000 steps for every row; only the pairing changes. Checkpoints and the contact
    sheet are written under `experiments/out/flow_matching_headroom/`. This is a visual experiment: it is not part of
    the pre-registered comparison and no number from it belongs in a table.

    Run:
        python -m experiments.studies.flow_matching.headroom.custom_couplings

CN: **刻意不同的耦合，同一个 CFM 目标。** headroom 的三条臂最终都接近 minibatch OT，因此动画看起来一样；本脚本用
    结构上不同的配对（随机、批内 OT、旋转 45°、对径交换）训练同一个流，说明配对真正决定的是什么。模型、优化器、
    批大小与 10 000 步完全相同，只改配对。仅作视觉实验，不进入预注册表格。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import ot
import torch

from experiments.studies.flow_matching.coupling.data import dataset
from experiments.studies.flow_matching.coupling.run import VelocityMLP
from experiments.studies.flow_matching.coupling.seeds import seed_int

CENTRES = np.array([[2.0 * np.cos(k * np.pi / 4), 2.0 * np.sin(k * np.pi / 4)] for k in range(8)])
VARIANTS = ("independent", "w2", "mode_rotate", "mode_opposite")
BATCH = 256
STEPS = 10000
LR = 1e-3
NOISE = 600
ROOT = "experiments/out/flow_matching_headroom"


def _modes(points: np.ndarray) -> np.ndarray:
    """EN: nearest of the eight ring centres. CN: 八个环心最近者。"""
    return np.argmin(((points[:, None, :] - CENTRES[None, :, :]) ** 2).sum(-1), axis=1)


def _partner(variant: str, x0: np.ndarray, data: np.ndarray, data_modes: np.ndarray,
             rng: np.random.Generator) -> np.ndarray:
    """EN: the data partner of every noise point, per variant. CN: 每个噪声点在各变体下的数据伙伴。"""
    if variant == "independent":
        return data[rng.integers(0, len(data), size=len(x0))]
    if variant == "w2":
        # CN: 每步抽一个 256 点的数据池，池内做精确 OT —— 与 headroom 的 B=256 臂一致。
        # EN: a fresh 256-point data pool per step, exact OT inside it -- the same rule as the B=256 arm.
        pool = data[rng.choice(len(data), size=len(x0), replace=False)]
        cost = ((x0[:, None, :] - pool[None, :, :]) ** 2).sum(-1)
        mass = np.full(len(x0), 1.0 / len(x0))
        return pool[ot.emd(mass, mass, cost).argmax(axis=1)]
    shift = 1 if variant == "mode_rotate" else 4
    target = (_modes(x0) + shift) % 8
    picked = np.empty_like(x0)
    for mode in range(8):
        rows = np.where(target == mode)[0]
        if rows.size:
            pool = np.where(data_modes == mode)[0]
            picked[rows] = data[rng.choice(pool, size=rows.size)]
    return picked


def train(variant: str, *, seed: int = 0, steps: int = STEPS, device: str = "cpu") -> str:
    """EN: train one variant and save its checkpoint. CN: 训练一个变体并保存 checkpoint。"""
    data = dataset("eight_gaussians", 8192, 0)
    data_modes = _modes(data)
    torch.manual_seed(seed_int("eight_gaussians", f"custom_{variant}", 0, seed, steps, "model"))
    rng = np.random.default_rng(seed_int("eight_gaussians", f"custom_{variant}", 0, seed, steps, "train"))
    model = VelocityMLP(dim=int(data.shape[1])).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(int(steps)):
        x0 = rng.normal(size=(BATCH, data.shape[1]))
        x1 = _partner(variant, x0, data, data_modes, rng)
        x0_t = torch.as_tensor(x0, dtype=torch.float32, device=device)
        x1_t = torch.as_tensor(x1, dtype=torch.float32, device=device)
        t = torch.rand(BATCH, 1, device=device)
        x_t = (1.0 - t) * x0_t + t * x1_t
        loss = ((model(x_t, t) - (x1_t - x0_t)) ** 2).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    path = f"{ROOT}/stage0_custom/{variant}_s{seed}_t{steps}.pt"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "dim": int(data.shape[1]), "variant": variant}, path)
    return path


def main() -> int:
    """EN: train every variant, then draw the contact sheet. CN: 训练所有变体，然后画拼图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from experiments.studies.flow_matching.headroom.visuals import _gif, _rollout_frames

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = f"{ROOT}/visuals"
    Path(out).mkdir(parents=True, exist_ok=True)
    paths = {variant: train(variant, device=device) for variant in VARIANTS}

    columns = (0, 5, 10)
    fig, axes = plt.subplots(len(VARIANTS), len(columns), figsize=(7.4, 9.0), sharex=True, sharey=True)
    for row, variant in enumerate(VARIANTS):
        saved = torch.load(paths[variant], map_location=device, weights_only=False)
        model = VelocityMLP(dim=int(saved["dim"])).to(device)
        model.load_state_dict(saved["state"])
        model.eval()
        frames = _rollout_frames(model, nfe=10, device=device, seed=0)
        _gif(frames, Path(out) / f"custom_{variant}_nfe10.gif", title=f"custom {variant}  NFE 10")
        for slot, (column, frame) in enumerate(zip(columns, frames[list(columns)])):
            ax = axes[row, slot]
            if row == 0:
                ax.set_title(f"t = {column / 10:.1f}", fontsize=9)
            ax.scatter(CENTRES[:, 0], CENTRES[:, 1], s=55, facecolors="none", edgecolors="#d0d0d0", linewidths=0.7)
            ax.scatter(frame[:, 0], frame[:, 1], s=3.5, color="#c04060", alpha=0.85)
            ax.set_xlim(-3.4, 3.4)
            ax.set_ylim(-3.4, 3.4)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if slot == 0:
                ax.set_ylabel(variant, fontsize=8)
        del model
    fig.suptitle("Same CFM, same budget, different coupling", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    sheet = Path(out) / "custom_couplings_sheet.png"
    fig.savefig(sheet, dpi=180, facecolor="white")
    plt.close(fig)
    print(sheet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
