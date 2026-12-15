# two_time_drift_toys — gradual two-time drift on native 2-D toys

**Question.** Does adding the gradual \((r,t)\) kernel-drift term to pMF improve the one-step
distribution over pMF alone and over the \((0,1)\)-only control? The implementation keeps the pMF
batch unchanged and adds a separate grouped drift batch with one \((r,t)\) per group.

This is a small CPU study, not an image-scale drifting claim.

## Losses

- **IntermediateDrift:** \(y=G_\theta(z_t,t)=F_\theta(z_t,0,t)\), positives \(p_0\), loss
  \(\|y-\mathrm{sg}(y+V_{p_0,q_{(t)}}(y))\|^2\).
- **IntermediateMultiDrift:** \(y=F_\theta(z_t,r,t)\), positives \(p_r\), loss
  \(\|y-\mathrm{sg}(y+V_{p_r,q_{(r,t)}}(y))\|^2\).
- **corner:** the \((r,t)=(0,1)\) special case, \(y=x_\theta(\epsilon,0,1)\) against clean
  data \(p_0\).

## Protocol

| item | setting |
| --- | --- |
| targets | `two_moons`, `checkerboard4`; native 2-D |
| arms | `pmf`; `corner` drift at \((0,1)\); `IntermediateDrift` at \(r=0\) for all \(t\); `IntermediateMultiDrift` over every \(r\le t\) |
| model | 128-wide, 3-hidden-layer SiLU MLP, `time_features=4`, x-prediction |
| pMF batch (legacy sampler) | 256 samples, 5 000 steps, Adam `1e-4`, one seed, `t~sigmoid(0.8+0.8N)`, `r=t` with probability 0.5, `min_time=0.05`, gradient clip 5 |
| drift batch | separate 256 samples; 2 groups of 128; 128 independent positives per group |
| drift field | Laplacian kernel, temperatures `(0.1, 0.5)` in per-group normalized units |
| drift scaling | features divided by the median pairwise distance of the group's positives; `min_gap=0.05`; `min_time=0.1` |
| drift weight | `lambda=10`; warmup 500 steps; `(0,1)` mass 0.1 and `r=0` mass 0.1 in the `IntermediateMultiDrift` sampler |
| metrics | ambient energy distance and sliced W2, each with a target-to-target floor; EMA and raw one-step samples; pMF/drift window losses |

The `corner` and `IntermediateDrift` arms are controls, not stages of the implementation. The
full method is `IntermediateMultiDrift`. The recorded outputs used the old labels `r0` for
IntermediateDrift and `all` for IntermediateMultiDrift; the numbers are unchanged.

> **Sampler note.** The recorded numbers use the legacy conditional-uniform sampler
> (`t~logit-normal(0.8,0.8)`, `r=t` with probability 0.5, else `r=tU`, `min_time=0.05`).
> The local config now writes those values explicitly. `TimeSamplerConfig` defaults to the
> paper-style sorted-independent logit-normal sampler; reruns with the default will differ.

## Run

```bash
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.two_time_drift_toys.run
PYTHONPATH=.:src .venv/bin/python -m experiments.studies.one_step.two_time_drift_toys.analyse
```

Outputs are under `experiments/out/one_step/two_time_drift_toys/` (git-ignored):
`records.json`, `samples_{target}_{arm}.npz`, `run.log`, `two_time_drift_toys.png`,
`two_time_drift_toys.csv`, and the caption file.

## Results

One seed, 5 000 steps, 128×3 SiLU MLP, Adam `1e-4`, `lambda=10`, legacy pMF and drift
samplers. Energy and sliced W2 are against a fresh target sample; the floor is a target-to-target
sample.

| target | arm | energy EMA | energy raw | energy floor | sliced W2 EMA | sliced W2 raw | sliced W2 floor | pMF window | drift window |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| two moons | pmf | 0.05015 | 0.04222 | 0.00058 | 0.19805 | 0.20275 | 0.02389 | 2.3276 | 0 |
| two moons | corner | **0.00975** | **0.01088** | 0.00058 | **0.08615** | **0.09193** | 0.02389 | 2.0967 | 0.02848 |
| two moons | IntermediateDrift | 0.01424 | 0.01479 | 0.00058 | 0.14030 | 0.13451 | 0.02389 | 1.1255 | 0.01567 |
| two moons | IntermediateMultiDrift | 0.01592 | 0.01610 | 0.00058 | 0.14622 | 0.14394 | 0.02389 | 1.2512 | 0.02038 |
| checkerboard | pmf | 0.06144 | 0.42239 | 0.00173 | 0.42804 | 0.82764 | 0.04785 | 12.1543 | 0 |
| checkerboard | corner | **0.01303** | **0.01054** | 0.00173 | **0.17154** | **0.16189** | 0.04785 | 6.0806 | 0.00327 |
| checkerboard | IntermediateDrift | 0.01339 | 0.02090 | 0.00173 | 0.18165 | 0.20859 | 0.04785 | 3.1307 | 0.00375 |
| checkerboard | IntermediateMultiDrift | 0.01577 | 0.02074 | 0.00173 | 0.18636 | 0.19031 | 0.04785 | 2.9949 | 0.00292 |

## Reading

1. **The drift term helps pMF substantially.** `corner` cuts energy from `0.05015` to
   `0.00975` on two moons and from `0.06144` to `0.01303` on checkerboard; sliced W2 falls by
   more than half on both. pMF alone is weak at this budget.
2. **The gradual `(r,t)` term does not beat the corner control.** `IntermediateMultiDrift` is
   `1.63×` the corner energy on two moons and `1.21×` on checkerboard; `IntermediateDrift` sits
   between them. Under this setup, adding intermediate drift pairs does not improve the one-step
   distribution.
3. **The pMF loss is not a quality ranking.** `IntermediateMultiDrift` has a lower pMF window
   than `corner` on both targets (`1.25` vs `2.10` and `2.99` vs `6.08`), but a worse sample. The
   drift windows are also not comparable across pair sets.
4. **This is not the pure \(L_{\text{Drift}}\) test.** Every arm still contains \(L_{\text{pMF}}\);
   `corner` is pMF plus ordinary drifting at \((0,1)\), not drifting alone. The pure-loss question
   is not answered by these numbers.
5. **Raw and EMA agree on the ranking.** The corner arm has the best raw energy on both targets;
   the IntermediateMultiDrift-vs-corner gap is present in both.

The honest summary is the one visible in the table: **pMF alone is poor, adding drift helps, and
the gradual \((r,t)\) variant adds nothing over the one-step corner in this hybrid.**

## Caveats

- One seed and 5 000 steps; no error bars.
- Native 2-D toys only. The projected Swiss-roll high-dimensional test is separate.
- The drift field is identity-feature kernel drifting; no learned encoder.
- The drift loss uses a per-group positive scale; `lambda=10` is fixed across arms and was chosen
  from a short loss-scale smoke run, not tuned for a win.
- `corner` and `IntermediateDrift` are controls for the gradual hypothesis; they are not the proposed method.
- The recorded run predates `TimeSamplerConfig`; the source now writes the legacy sampler
  explicitly, and near-identity drift groups are filtered rather than resampled, so an exact rerun
  may differ.
- **This is not a pure \(L_{\text{Drift}}\) study.** Every arm contains pMF. The pure-loss
  experiment remains separate.
