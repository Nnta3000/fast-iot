# methods — reference experiments and method comparisons

**Status: REFERENCE / HISTORICAL, not a study.** These are the small-instance experiments from the
spec (`AGENTS.md` §5) and the method-comparison drivers. They are kept because reports and tests
refer to them, not because they produce current results. The current exact/relaxed studies are in
`studies/iot/synthetic/{scaling,marginals,families}/`.

## Entry points

| file | question | status |
| --- | --- | --- |
| `exact/e0_fixed_fg.py` | fix `(f*, g*)` from the OT solver and report the feasible θ range per coordinate | reference; `AGENTS.md` §5 e0 |
| `exact/e1_full_master.py` | full-edge master: `δ*`, θ ranges, distance to `θ*` | reference |
| `exact/e2_loop_vs_full.py` | does the edge-generation loop reproduce the full master? | reference |
| `exact/e3_scaling.py` | time, `|F|`, iterations as `m=n` grows | reference; seed convention is historical |
| `exact/inverse_ot_method_comparison.py` | exact vs entropic vs subgradient on planted instances | historical comparison |
| `exact/cutting_plane_benchmark.py` | the Kelley cutting-plane arm | retired (`EXPERIMENTS.md` #9) |
| `exact/build_pycupdlpx_cuda13.py` | CUDA-13 shim for HELLO-OT's native CuPDLPx extension | build helper |
| `entropic/entropic_psd_moment_fit.py` | entropic PSD metric fitting (a differentiable-OT learner, not the constraint-generation solver) | separate method |

## Run

```bash
# e0 requires no unknown (f, g) and is the quickest sanity check
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.synthetic.methods.exact.e0_fixed_fg

# the two comparison drivers take their own configuration; read their docstrings
PYTHONPATH=. .venv/bin/python -u -m experiments.studies.iot.synthetic.methods.exact.inverse_ot_method_comparison --help
```

Output goes to `experiments/studies/iot/synthetic/methods/exact/out/` (git-ignored).

## Where the results are

`AGENTS.md` §5 defines the e0–e3 questions. The current synthetic results are in
`reports/superseded/{SCALING,MARGINAL,FAMILY}_REPORT.md` and the component reports; the
method-comparison numbers are historical and should not be mixed into current tables. The EOT
family has its own index in `reports/current/eot/README.md`.

## Open

- This directory is a toolbox, not a study: decide whether to retire the unused drivers to
  `legacy/` or keep them as the executable form of `AGENTS.md` §5.
- `e3_scaling.py`'s seed convention is explicitly historical (`benchmarks/PROTOCOL.md` §1).
