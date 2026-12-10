"""
EN: **Evaluate the surviving `mac_full` toy checkpoints.** The Stage 0 `mac_full` training job for the 2-D targets was
    interrupted after writing checkpoints but before writing records, so the arm that matters most (the model's own
    coupling) is missing exactly where the picture is clearest. This script only evaluates: it loads each surviving
    75 KB checkpoint, runs the study's own `evaluate`, and writes a records file that `analyse.py` already globs
    (`stage0*/records.json`). No training, no new metric.

CN: **评估幸存的 `mac_full` 玩具 checkpoint。** Stage 0 的二维目标训练在写完 checkpoint、写记录之前被中断，
    于是最贴近"自耦合"想法的那条臂恰好缺在最容易看出差别的 2D 目标上。本脚本只做评估：读取每个 75 KB 的
    checkpoint，调用研究自带的 `evaluate`，写出 `analyse.py` 会自动合并的 `stage0*/records.json`。不训练、不新增指标。

    python -m experiments.studies.flow_matching.headroom.eval_mac
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import torch

from experiments.records import RunLog, RunRecord, write_records
from experiments.studies.flow_matching.coupling.run import VelocityMLP
from experiments.studies.flow_matching.headroom.common import BATCH, evaluate

OUT = Path("experiments/out/flow_matching_headroom")
SOURCE = OUT / "stage0_mac"
TARGET_FILE = OUT / "stage0_mac_eval" / "records.json"
STEP_SOURCE = 10000
STEP_TARGET = 10000
PATTERN = re.compile(r"^(?P<target>[a-z0-9_]+)_mac_full_s(?P<seed>\d+)_t(?P<steps>\d+)\.pt$")


def _commit() -> str:
    """EN: short commit of this tree. CN: 本工作树的短 commit。"""
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - the commit string must never fail a run
        return "unknown"


def main() -> int:
    """EN: entry point. CN: 入口。"""
    if not SOURCE.is_dir():
        raise SystemExit(f"missing checkpoints: {SOURCE}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    TARGET_FILE.parent.mkdir(parents=True, exist_ok=True)
    log = RunLog(TARGET_FILE.parent / "run.log")
    log.line(f"source {SOURCE} -> {TARGET_FILE}; device {device}")

    rows: list[RunRecord] = []
    for path in sorted(SOURCE.glob("*.pt")):
        match = PATTERN.match(path.name)
        if match is None or int(match["steps"]) != STEP_SOURCE:
            log.line(f"skip {path.name}")
            continue
        target, seed = match["target"], int(match["seed"])
        saved = torch.load(path, map_location=device, weights_only=False)
        model = VelocityMLP(dim=int(saved["dim"])).to(device)
        model.load_state_dict(saved["state"])
        model.eval()
        evaluated = evaluate(model, name=target, seed=seed, device=device)
        for row in evaluated:
            rows.append(RunRecord(
                study="flow_matching_headroom", geometry=target, arm="mac_full", k=int(saved["dim"]),
                m=BATCH, draw=seed,
                metrics={**row, "train_seconds": float("nan"), "coupling_seconds": float("nan"),
                         "teacher_seconds": 0.0, "bank_seconds": 0.0, "extra_forward_evals": 2.0},
                config={"stage": "toys", "dataset": target, "arm": "mac_full", "seed": seed,
                        "steps": STEP_TARGET, "batch": BATCH, "mac_reg": 0.5, "warmup": 32,
                        "teacher_steps": 0, "bank_size": 0, "sampler": "euler", "nfe": int(row["nfe"]),
                        "device": device, "commit": _commit(), "evaluated_from": path.name},
                extra={}))
        log.line(f"[{target}] mac_full s{seed}: " + " ".join(
            f"NFE{int(r['nfe'])}={r['sw2']:.3f}" for r in evaluated))
        del model
    write_records(TARGET_FILE, rows,
                  provenance={"question": "evaluate the surviving mac_full 2-D checkpoints (records were never written)",
                              "source": str(SOURCE), "steps": STEP_TARGET, "device": device,
                              "note": "checkpoints were trained by the interrupted stage0 mac job; nothing was retrained",
                              "commit": _commit()})
    log.line(f"wrote {TARGET_FILE} ({len(rows)} rows)")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
