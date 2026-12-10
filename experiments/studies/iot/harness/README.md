# iOT / OT experiment harness

**Scope: inverse-OT and OT experiments only.** This package owns the shared `RunConfig`, data
loaders, solver assembly, records, metrics and launchers used by `experiments/studies/iot/**` and
the iOT figures. It is **not** a general experiment harness.

Flow-matching studies use `src/flow_matching` and its own `ExperimentSpec` / Hydra config; they must
not import this package. Generic runtime helpers that both lines need live at `experiments/preflight.py`; do not
reintroduce them here.

`RunRecord` / `RunLog` moved to `experiments/records.py` so both research lines can share the record
envelope without depending on this package.
