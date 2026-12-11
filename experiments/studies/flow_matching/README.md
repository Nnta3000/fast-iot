# flow_matching — forward OT for generative modelling

Three studies share the `src/flow_matching` library. They are **not** inverse-OT experiments and
their numbers say nothing about iOT. Each subdirectory owns one question, its configs, a thin
runner and its analysis; the training mechanisms live in `src/flow_matching`.

| study | question | report |
| --- | --- | --- |
| `coupling/` | does an exact/global coupling beat minibatch OT at equal steps? | `coupling/README.md` (v2; v1 superseded) |
| `headroom/` | is there coupling headroom beyond W2 OT for a model-aligned/teacher coupling? | `headroom/README.md` + `LEVEL0_*` reports |
| `cost_learning/` | does a learned or fixed alternative ground cost improve toy OT-CFM? | `cost_learning/README.md`, `RESULTS*.md` |

Records keep their historical names under `experiments/out/records/flow_matching_coupling_v{1,2}/`
and `experiments/out/flow_matching_headroom/`, `experiments/out/flow_matching_cost_learning/`;
moving records would break every report, so they are not moved.

The shared library is `src/flow_matching/`; its contract is `src/flow_matching/SPEC.md`. A study
directory may contain configs, analysis and study-specific cost/arm definitions, but not a trainer,
a coupling, an EMA, a Sinkhorn solver or a MAC cost.

One-step methods (the drifting trainer) are a separate axis in `../one_step/`; they have no
coupling and no NFE sweep, so they are not another arm of these coupling studies.
