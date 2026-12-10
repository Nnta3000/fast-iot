"""Run directories and append-only logs.

CN: 文件系统是记录的真相来源；TensorBoard 只是可选的实时视图。
EN: The filesystem is the source of truth; TensorBoard is an optional live view.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from ..contracts import TrainStats


def _git_state() -> dict[str, object]:
    """Return the commit and dirty flag without failing outside a checkout."""

    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args],
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {
        "commit": run("rev-parse", "HEAD") or "unknown",
        "dirty": bool(run("status", "--porcelain")),
    }


@dataclass
class RunLogger:
    """One `(experiment, arm, seed)` run directory."""

    directory: Path
    config: Mapping[str, object]
    tensorboard: bool = True
    _writer: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "checkpoints").mkdir(exist_ok=True)
        (self.directory / "samples").mkdir(exist_ok=True)
        (self.directory / "config.json").write_text(
            json.dumps(self.config, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        (self.directory / "git.json").write_text(
            json.dumps(_git_state(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        if self.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self._writer = SummaryWriter(log_dir=str(self.directory / "tensorboard"))
            except ImportError:
                self._writer = None

    def log(self, stats: TrainStats) -> None:
        """Append one step to `metrics.jsonl` and the optional TensorBoard writer."""
        row = {
            "step": stats.step,
            "loss": stats.loss,
            "lr": stats.lr,
            "grad_norm": stats.grad_norm,
            **dict(stats.extra),
        }
        with (self.directory / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        if self._writer is not None:
            writer = self._writer
            writer.add_scalar("train/loss", stats.loss, stats.step)  # type: ignore[attr-defined]
            writer.add_scalar("train/lr", stats.lr, stats.step)  # type: ignore[attr-defined]
            for key, value in stats.extra.items():
                writer.add_scalar(f"train/{key}", value, stats.step)  # type: ignore[attr-defined]

    def record(self, metrics: Mapping[str, float], *, steps: int, final_loss: float) -> Path:
        """Write `record.json` and return its path."""
        path = self.directory / "record.json"
        path.write_text(
            json.dumps(
                {"steps": steps, "final_loss": final_loss, "metrics": dict(metrics)},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return path

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()  # type: ignore[attr-defined]
            self._writer = None
