# harness — shared experiment machinery

**Status: CURRENT.** Every driver imports from here; no driver should re-implement these. The
directory map is below. `experiments/README.md` has the study-level map.

## Core

| module | what it owns |
| --- | --- |
| `config.py` | `RunConfig` / `RunSpec` and the single argparse builder |
| `driver.py` | `make_split`, `score_arms`, `run_cells` — the loop shared by the T1/T2 studies |
| `records.py` | `RunRecord` and the JSON schema |
| `preflight.py` | memory/device checks before a heavy run |
| `cache.py` | slice/feature cache |
| `gpu.py`, `watchdog.py` | device selection and the RSS/`MemAvailable` watchdog |
| `solver.py` | `fit_full_lp` and the shared solver assembly (`plan`, `theta_set`, `RegretMasterSolver`) |
| `registry.py` | feature/geometry registry and `fit_geometry` / `apply_geometry` |
| `e1_metrics.py`, `e2_scale.py` | reference metrics used by the E1/E2 checks |

## Data and domains

| module | domain |
| --- | --- |
| `datasets.py`, `data.py` | loaders and splits; the only place a study's data preamble belongs |
| `dinov2.py` | the DINOv2 pool4 encoder (arrays in, features out) |
| `synthrad.py` | SynthRAD slice loading and the `(patient, z)` split |
| `faust.py`, `faust_match.py` | FAUST meshes, descriptors, cost matrix, geodesic error |
| `nicp_pairing.py` | NSR/NICP pairing decoder |
| `nmi_helpers.py` | pixel-MI construction and pairing scores |
| `discriminates.py` | the same-centre discrimination gate a pairing metric must pass |
| `master_probe.py` | `RecordingMaster`, used by the corner/challenge drivers |
| `lib/` | generators (`planting`, `marginals`, `families`) and `runner.py` for the synthetic axes |

## Rules

- A driver does not load data, assemble a solver or define a JSON schema itself.
- A learned `θ` is applied in the space it was fitted in; `registry.fit_geometry` +
  `apply_geometry` enforce this, with an assertion.
- Memory is measured, not estimated: the watchdog and `preflight` are the two mechanisms.
- Every run writes `run.log` and `records.json` next to its output; a long job launched with plain
  `python -u` still leaves a record.
