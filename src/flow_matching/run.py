"""Command-line entry point for a Hydra-configured flow-matching experiment.

CN: 用法：`python -m flow_matching.run` 或 `python -m flow_matching.run arms.0.coupling.lam=0.2`。
EN: Usage: `python -m flow_matching.run` or
`python -m flow_matching.run arms.0.coupling.lam=0.2`.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from .experiment import run_experiment
from .hydra_config import _to_experiment


@hydra.main(version_base=None, config_path="conf", config_name="experiment")
def main(config: DictConfig) -> None:
    """Compose the config, run all arms × seeds, print the written records."""
    spec = _to_experiment(config)
    records = run_experiment(spec, resume=spec.resume, dry_run=spec.dry_run)
    for path in records:
        print(path)


if __name__ == "__main__":
    main()
