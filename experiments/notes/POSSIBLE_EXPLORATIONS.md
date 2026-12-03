# Possible explorations: optimal transport, inverse OT and flow matching

Status: draft for discussion, December 2026. Nothing below has been run. All thresholds are placeholders to be frozen *after* a calibration step (Section 4), not before.

---

## 0. Context and scope

**What is closed.** Adding a learned or model-aligned cost to the flow-matching coupling was tested and gave no credited gain (Level 0 Section 4: 4 instances, 14 arms, 5 seeds, frozen rule at NFE 4). Exact inverse OT as a route to generalising correspondences was tried and was inconclusive. On CIFAR-10, W2 coupling beat independent coupling by about 90, 18 and 5 FID at 2, 4 and 8 steps, and `mac_full` and `teacher_routed_ot` did not beat W2.

**What this document does.** It lists four explorations that remain open, states for each what is already published (with links), where the gap is, and a three-tier test plan: toy, preliminary, large scale. Each tier has a go/no-go gate so that a negative result stops the exploration early.

**Explicitly out of scope.** Exact iOT as a generalisation objective, the R\* score (found uninformative), photomosaic, and the multi-omics, matching-market and morphing applications (each would restart the "what is the objective" problem).

**Evidence labels used below.**

- **[full]**: I read the paper's method and experiments.
- **[abs]**: abstract or search snippet only; treat my description as provisional.
- **[unverified]**: a claim I could not confirm (listed in Section 7).

---

## 1. Summary of the explorations

| ID | Question | Prior-art density | Expected cost to a first answer | Priority |
|---|---|---|---|---|
| E1 | Does selecting a low-parameter OT cost by held-out-marginal prediction beat standardised-Euclidean, constructed-metric and OT-interpolation baselines for snapshot coupling? | High (PACE, Scarvelis–Solomon, reference-fitting line) | Toy: days. Preliminary: about a week. | 2 |
| E2 | Does a *linear, frequency-weighted* W2 cost (e.g. low-pass) improve noise-to-image coupling over pixel W2 at 1–4 steps? | Low for the cost itself; adjacent work on priors | Toy: 1–2 days. Preliminary: about a week of GPU. | 1 |
| E3 | If transport cost does not predict few-step quality, which coupling statistic does? | Low to moderate (very recent theory, no predictive diagnostic found) | Toy: days, no retraining. | 1 (cheap, runs on existing artefacts) |
| E4 | Side tracks: pool-size sweep for `teacher_routed_ot`, MAC on Shortcut models with an r-control, Brenier gradient-field test | Pool sweep: precedent exists. MAC/Shortcut: open. | Varies | 3 |

Suggested order: E3 on existing artefacts, then E2, then decide on E1.

---

## 2. Corrections to earlier statements

1. **Metric Flow Matching** constructs a data-dependent metric (LAND or RBF type) and then learns interpolants under it. It does not learn the metric from snapshots or select it by held-out error, and it leaves the pairing fixed. Earlier I described it too loosely.
2. **A "σ-only tuning" control is empty for exact OT**, because a global cost scale does not change an unregularised plan. It matters only with entropic regularisation. The meaningful trivial baseline is the fixed diagonal metric implied by standardisation or whitening.
3. **The frozen threshold in Level 0 Section 4 (0.05)** was as large as the whole independent-to-best gap on checkerboard4 w16 (0.052). Every future threshold must be calibrated against the gap it is meant to detect (Section 4).

---

## 3. Explorations

### E1. Held-out-selected OT cost for snapshot coupling

**Setting.** Population snapshots at times t₁<…<t_K with no cross-time correspondence (single-cell, particle tracking). OT couples consecutive snapshots, the coupling feeds flow matching or displacement interpolation, and the cost is normally squared Euclidean in a chosen embedding.

**Idea.** Parametrise the cost with few parameters and choose them by predicting a held-out time point. The held-out error is an external signal the cost does not optimise directly, which is what was missing in the CIFAR and toy loops.

Cost ladder (each rung adds parameters):

1. Standardised Euclidean (fixed diagonal metric from preprocessing; the real baseline).
2. Learned diagonal metric: c(x,y) = Σᵢ wᵢ(yᵢ−xᵢ)².
3. Learned Mahalanobis: (y−x)ᵀA(y−x), A positive definite.
4. Mahalanobis plus linear drift: ‖y−x−Δt·Bx‖²_A. This is the entropic-OT-with-OU-reference formulation (already published, see below).

Optimise with a derivative-free outer loop (CMA-ES or Bayesian optimisation) on held-out error. This avoids differentiating through plans.

**Prior art (what is already done).**

- Learned metric from snapshots, self-consistency objective plus regulariser to avoid collapse: Scarvelis & Solomon [full]. Not selected by held-out error. From the appendix, the metric appears to be learned from all time points while evaluation drops some (my reading; verify).
- Constructed anisotropic metric used to refine the OT coupling, with held-out snapshot evaluation: PACE (2026) [full]. Closest competitor. The metric comes from local PCA of neighbours with one strength parameter α. Whether α is tuned on held-out data is not stated in what I read. Some baseline numbers look unusually weak (OT-CFM on Schiebinger2019), so its headline gains need careful reading.
- Reference-process fitting as ground-cost learning and inverse OT, with OU or neural drift families: Zhang [full], Shen–Berlinghieri–Broderick [abs], mvOU Schrödinger bridges [abs], APPEX [abs]. Rung 4 is essentially covered. These papers note non-identifiability of non-conservative drift from snapshots.
- Metric or Lagrangian priors that are constructed or chosen, not selected by held-out error: Metric Flow Matching [abs], MIOFlow [abs], NLSB [abs], CLSB [abs].
- Hard baseline: plain interpolation of the OT map between consecutive snapshots ("OT-Interpolate") [abs, Cell-MNN paper].

**Gap.** I found no controlled study that (i) selects a low-parameter OT cost ladder by held-out-marginal prediction, (ii) uses nested held-out times so that selection and reporting differ, (iii) includes a same-parameter-count random-metric control, and (iv) has synthetic ground truth with a known metric plus an isotropic null case. Absence from about ten searches is not proof of absence.

**Honest framing.** A rigorous evaluation of *whether learning the cost helps at all*, not a new method. PACE already occupies "better cost, better coupling".

**Hypotheses and criteria (placeholders).**

- H1: on synthetic anisotropic data, rung 2 or 3 beats standardised Euclidean in held-out W2 and recovers the true metric's eigendirections.
- H1-null: on isotropic synthetic data, learned costs match standardised Euclidean (no harm).
- H2: on real data, the best rung beats the best of {standardised Euclidean, PACE-style constructed metric, OT-Interpolate} on a *different* held-out time from the one used for selection.
- Stop rule: if H1-null fails (the learned cost hurts under the null), or H2 fails in at least 3 of 5 seeds on reported times, stop.

**Risks.** Identifiability (marginals do not fix the cost); noisy held-out error with only five time points; selection noise (hence nested times); degenerate costs (monitor eigenvalue ranges, keep the parameter count small); PACE may already be stronger.

**Plan.**

*Toy tier (days, CPU or the 4060).*

- Data: simulate particles under an SDE with known anisotropic diffusion and drift in d = 2, 5, 10, with K = 6–8 snapshots and 500–2000 points each. Include an isotropic, no-drift null and a case with an uninformative nuisance coordinate of large variance.
- Arms: standardised Euclidean; learned diagonal; learned Mahalanobis; Mahalanobis plus linear drift; random metric with matched parameter count; PACE-style local-PCA metric (re-implemented); OT-Interpolate. Entropic ε tuned identically for every arm that uses it.
- Selection on held-out time A, reporting on held-out time B (and the reverse). Five seeds.
- Metrics: held-out W1 and W2, MMD, plan agreement with the true coupling, eigenvector alignment with the true metric.
- Gate: H1 and H1-null both pass. Otherwise stop.

*Preliminary tier (about a week).*

- Datasets: embryoid body in 5D PCA with leave-one-out over t1, t2, t3 (the TrajectoryNet protocol), plus the 2D benchmarks used by PACE (Ocean, two-branch) for cross-checking.
- Add a small neural flow-matching stage on top of the best coupling to check that conclusions survive the extra approximation.
- Compare against published numbers only when the protocol matches exactly (papers use leave-one-out, leave-two-out and leave-particles-out).
- Gate: H2 passes on the nested held-out time in at least 3 of 5 seeds.

*Large-scale tier.*

- 50D and 100D PCA (iPSC-Liu, Schiebinger2019, CITE and Multiome splits), running the released PACE code as a baseline.
- Study dimension scaling: distance concentration may make parameter-rich costs unlearnable. Report how many parameters the held-out signal can support.
- Gate: a result that survives against PACE and OT-Interpolate on at least two datasets, or a clean negative.

---

### E2. Linear, frequency-weighted W2 for noise-to-image coupling

**Setting.** Flow matching pairs Gaussian noise z with images x. Minibatch or large-pool W2 in pixel space gave large few-step gains on CIFAR-10, but pixel distance in d = 3072 may be a weak similarity measure.

**Obstacle with encoder costs.** A nonlinear pretrained encoder cannot be applied to z (features of noise are meaningless), so ‖E(z)−E(x)‖² is undefined. A projected variant ‖z−P·E(x)‖² depends on an arbitrary P. A latent-space flow changes the model, not only the coupling.

**Idea.** Use costs that *are* defined for noise: linear maps. With L a low-pass filter (or a general PSD weighting), c(z,x) = ‖L(z−x)‖² is a Mahalanobis cost, a frequency-weighted W2. Controls: high-pass, random linear projection of equal rank, PCA-whitened cost.

**Prior art.**

- Minibatch and global OT coupling: Multisample FM [abs] and OT-CFM [abs] (concurrent origins), LOOM-CFM [abs, id unverified], large Sinkhorn couplings [abs], semidiscrete FM [abs], AlignFlow [abs], scaling online OT minibatches [full].
- Closest in spirit: "Designing OT Flows" (2026) [full]. It does not change the cost. It replaces the prior with a low-frequency projection of the data so that the identity pairing is OT-optimal, with large few-step gains on CIFAR-10. Its ablation shows OT-optimality is necessary but not sufficient (random masks are 100% OT-identity yet give FID above 200).
- OT-FM already appears as a baseline in an autoencoder latent space there, so "W2 in a latent space" exists but is not isolated against pixel W2 on the same dataset.
- Coupling cost versus routing: "Beyond Transport Cost" [abs].
- Distance concentration in high dimension reducing cost contrast: PACE appendix [full].
- Similar-sounding but different: Coupled Flow Matching (Gromov–Wasserstein between data and embeddings, for controllable latents) [abs].

**Gap.** I found no paper using a frequency-weighted or other linear-weighted *cost* for the noise-to-data coupling. Novelty is unchecked: run two more searches ("minibatch OT downsampled space", "low-pass cost coupling") before investing.

**Hypotheses and criteria (placeholders).**

- H1: low-pass W2 gives lower FID than pixel W2 at 2 and 4 steps, with matched pool size and training budget.
- H1-control: high-pass and random-projection costs are not better than pixel W2 (otherwise the effect is not about low frequencies).
- Interpretation caveat: the low-pass cost leaves high-frequency pairing random, so improvements may come from reduced distance concentration, not from "semantics".

**Risks.** Gains may be absorbed by the pool-size effect (a lower-dimensional cost may simply behave like a larger effective pool); the benefit may vanish at 8+ steps (expected); effect sizes small relative to FID seed noise.

**Plan.**

*Toy tier (1–2 days, 4060).*

- Data: synthetic Gaussian random fields with power-law spectrum at d = 64–256 (a controllable stand-in for natural images), plus a mixture with spectrum-independent structure as a negative case.
- MLP flows, NFE 1–8, arms: independent, pixel W2, low-pass W2 at several cutoffs, high-pass, random projection, whitened. Metrics: curvature, exact W2 to the data, sliced and exact distance of generated samples to the target, five seeds.
- Gate: low-pass beats pixel W2 on at least one spectrum-structured instance and not on the negative case.

*Preliminary tier (about a week).*

- CIFAR-10 short runs, with an early-stage protocol like the 10%-of-training checkpoint used by the Designing OT Flows α sweep. FID at NFE 2 and 4, two seeds, pool sizes 128 and 1024 to separate the cost effect from the pool effect.
- Gate: a consistent FID gain over pixel W2 at equal pool size in both seeds, with controls behaving as predicted.

*Large-scale tier.*

- Full-length CIFAR-10 (reference: Designing OT Flows reports roughly 28 h per 400k-step run on an A5000-equivalent, as an upper cost reference), three seeds, NFE 1, 2, 4, 8, adding cutoff sweep and pool-size sweep. Optionally a latent-space replication.
- Compare to published numbers only for the same architecture and recipe.

---

### E3. What predicts few-step quality if transport cost does not?

**Motivation.** Your own data disagree with the "lower transport cost is better" story: `mac_full` and the learned MLP cost improved in-support fraction yet worsened exact W2; on CIFAR, loss on W2-coupled pairs ordered the arms exactly as FID at 4 steps (Part A). The literature points the same way: OT-optimality alone is insufficient (Designing OT Flows), and similar cost can come with different routing (Beyond Transport Cost).

**Candidate diagnostics.**

- Conditional velocity-target variance at fixed (t, x), as in the target-uncertainty quantity analysed by Chen & Levine [full].
- Routing disagreement with the OT plan (semidiscrete or exact), per Beyond Transport Cost [abs].
- Curvature of the learned trajectories, per Lee et al. and Designing OT Flows.
- Loss on W2-coupled pairs (your Part A).
- Plan statistics from Section 4 of Level 0: distinct-partner fraction, entropy, occupancy per region.

**Gap.** Theory on why OT couplings help is recent and growing, but I did not find a *predictive* diagnostic (computed from a coupling or short-run quantity, validated against few-step FID across many couplings).

**Hypotheses and criteria (placeholders).**

- H1: at least one diagnostic computable *before or very early in training* rank-predicts few-step quality across couplings.
- Rank correlation needs enough arms: with 5 arms a Spearman coefficient is almost uninformative. Target 15 or more couplings (pool sizes, entropic ε, low-pass cutoffs from E2, MAC variants, independent).

**Plan.**

*Toy tier (days, no retraining).*

- Recompute all diagnostics from the saved plans and sample clouds of the 281 Level 0 Section 4 runs. Check whether any diagnostic ranks the arms by in-support fraction, coverage and exact W2 at NFE 4 better than transport cost does.
- Gate: a diagnostic with a clear, seed-stable rank relation. Otherwise report a negative and stop.

*Preliminary tier.*

- Extend the toy grid to 15–30 couplings by varying ε, pool size and cost (including E2's costs), then correlate with NFE 2 and 4 quality, with leave-one-family-out validation so a diagnostic is not fitted to one family.

*Large-scale tier.*

- On CIFAR-10, compute diagnostics on existing checkpoints and on new short runs, and test whether the diagnostic chooses the better of two *unseen* couplings. This is the decisive test.

---

### E4. Side tracks

**E4a. Pool-size sweep for `teacher_routed_ot` (prepared, about 8.6 GPU-hours).** The plain-W2 pool sweep has precedent (large Sinkhorn couplings, semidiscrete FM, scaling online OT minibatches). The open part is only whether teacher-routed OT recovers once it is no longer starved at pool 128. Run it only if you want that arm closed; its value rises if the E3 grid reuses the same runs.

**E4b. MAC on Shortcut models with an r = 0 control (Level 2).** The only test of MAC's headline claim. The MAC paper's gains are on Shortcut models and it reports no r = 0 control; plain flow-matching gains are about 1 FID or less. Requires frozen thresholds including the control and a cost estimate before approval. Not approved.

**E4c. Brenier gradient-field test.** A map is an OT (Brenier) map only if its velocity field is a gradient, so the Jacobian should be symmetric. Test the antisymmetric part of ∂v/∂x at t = 0 for flows trained under independent versus W2 coupling, first on 2D toys, then via Jacobian-vector products on a small image model. Modest on its own but cheap and theory-clean; it also connects to E3 as a candidate diagnostic.

---

## 4. Cross-cutting protocol

1. **Calibrate before freezing.** For each instance, measure the gap between the weakest and strongest baselines and the seed SEM, then set the detection threshold well below the gap (the 0.05 rule was as large as the gap it had to detect).
2. **Freeze in advance:** arms, controls, metrics, thresholds, seeds, held-out times, stopping rule, and which results are labelled EXPLORATORY.
3. **Nested selection.** Anything tuned on a held-out time or validation signal is reported on a different one.
4. **Mandatory controls:** independent coupling; best simple baseline; a random or irrelevant variant with the same parameter count; a null instance where no gain is expected.
5. **Report two metrics that can disagree** (as the in-support fraction and exact W2 did). A claim needs both, or an explicit statement of the trade-off.
6. **Recompute from records,** never from summaries. Keep temperatures and regularisers scale-free. Watch for degenerate costs (eigenvalue ranges, plan entropy, distinct partners).
7. **State the scope** with every result (plain flow matching, NFE range, toy or real, number of seeds). Shortcut-model claims stay untested unless E4b is run.
8. **No single-seed or capped runs as results.**

---

## 5. Order and decision gates

1. **E3 toy tier** (days, no new training). Gate: any diagnostic that beats transport cost.
2. **E2 toy tier** (1–2 days) after two more novelty searches. Gate: low-pass beats pixel W2 on spectrum-structured data and not on the negative case.
3. **E2 preliminary tier**, reusing E3's diagnostics on the new couplings.
4. **E1 toy tier** only if you want the evaluation-study framing. Gate: H1 and H1-null.
5. E4 items on request.

If E2 and E3 both fail at their toy gates, the remaining defensible output is the negative-result write-up: no headroom for model-aligned or learned couplings over W2 in plain flow matching at ≤ 8 steps, plus the controlled evidence for why.

---

## 6. References

Links are arXiv abstract pages unless marked. "Earliest known" means the earliest I found; priority is not verified.

### Snapshot coupling, trajectory inference, learned costs (E1)

| Role | Paper | Link | Read |
|---|---|---|---|
| Origin (OT for snapshots) | Schiebinger et al., Waddington-OT, *Cell* 2019 | https://doi.org/10.1016/j.cell.2019.01.006 (no arXiv) | not read |
| Theory | Lavenant et al., Toward a mathematical theory of trajectory inference | https://arxiv.org/abs/2102.09204 | abs |
| Identifiability limits | Weinreb et al., Fundamental limits on dynamic inference from single-cell snapshots, *PNAS* 2018 (no arXiv) | (journal) | not read |
| Protocol and baseline | Tong et al., TrajectoryNet | https://arxiv.org/abs/2002.04461 | abs |
| Close method | Scarvelis & Solomon, Riemannian metric learning via OT | https://arxiv.org/abs/2205.09244 | full |
| Close method (closest competitor) | PACE: geometry-aware bridge transport | https://arxiv.org/abs/2605.18587 | full |
| Close method | Zhang, Joint trajectory and network inference via reference fitting | https://arxiv.org/abs/2409.06879 | full |
| Close method | Shen, Berlinghieri, Broderick, Multi-marginal Schrödinger bridges with iterative reference refinement | https://arxiv.org/abs/2408.06277 | abs |
| Close method | Learning non-equilibrium diffusions with Schrödinger bridges (mvOU reference) | https://arxiv.org/abs/2505.16644 | abs |
| Close method | APPEX: drift, diffusion and causal structure from snapshots | https://arxiv.org/abs/2410.22729 | abs |
| Related theory | Gu, Chien, Greenewald, Partially observed trajectory inference | https://arxiv.org/abs/2406.07475 | abs |
| Metric or Lagrangian priors | Metric Flow Matching | https://arxiv.org/abs/2405.14780 | abs |
| | MIOFlow | https://arxiv.org/abs/2206.14928 | abs |
| | Neural Lagrangian Schrödinger bridge | https://arxiv.org/abs/2204.04853 | abs |
| | Correlational Lagrangian Schrödinger bridge | https://arxiv.org/abs/2402.10227 | abs |
| Baseline | Cell-MNN / explicit single-cell dynamics (introduces "OT-Interpolate" benchmark) | https://arxiv.org/abs/2510.02903 | abs |
| Protocol survey | Wasserstein Lagrangian residuals (lists LPO, L1O, L2O protocols) | https://arxiv.org/abs/2610.03679 | abs |
| Other single-cell FM | Multi-marginal FM with adversarially learnt interpolants | https://arxiv.org/abs/2510.01159 | abs |
| Other single-cell FM | Lagrangian Flow Matching | https://arxiv.org/abs/2605.15419 | abs |
| Other single-cell FM | Neural Wasserstein Splines | https://arxiv.org/abs/2610.19878 | abs |

### Coupling in flow matching (E2, E3, E4)

| Role | Paper | Link | Read |
|---|---|---|---|
| Origin (concurrent) | Pooladian et al., Multisample Flow Matching | https://arxiv.org/abs/2304.14772 | abs |
| Origin (concurrent) | Tong et al., Conditional flow matching / OT-CFM | https://arxiv.org/abs/2302.00482 | not read |
| Scaling couplings | Zhang et al., On fitting flow models with large Sinkhorn couplings | https://arxiv.org/abs/2506.05526 | abs |
| Scaling couplings | Mousavi-Hosseini et al., Flow matching with semidiscrete couplings | https://arxiv.org/abs/2509.25519 | abs |
| Scaling couplings | Chen & Levine, Scaling online OT minibatches for flow matching | https://arxiv.org/abs/2610.18838 | full |
| Global assignment | AlignFlow (semidiscrete OT) | https://arxiv.org/abs/2510.15038 | not read |
| Global assignment | LOOM-CFM (id from snippet) | https://arxiv.org/abs/2603.15279 | abs, **verify id** |
| Model-aligned | Lin, Yao, Liu, Beyond OT: model-aligned coupling (MAC) | https://arxiv.org/abs/2505.23346 | read earlier |
| Structured prior | Malnick et al., Designing optimal transport flows | https://arxiv.org/abs/2606.04092 | full |
| Cost versus routing | Beyond Transport Cost: routing differences between FM and OT | https://arxiv.org/abs/2610.05921 | abs |
| Theory | Boïté, Delon, Nadjahi, Expected batch OT plans | https://arxiv.org/abs/2605.12174 | not read |
| Theory | Chambolle & Hertrich, Limit points of reflow with minibatch OT | https://arxiv.org/abs/2608.07042 | not read |
| Conditional setting | Cheng & Schwing, The curse of conditions (C2OT) | https://arxiv.org/abs/2503.10636 | abs |
| Anisotropic noise | Carré du champ flow matching | https://arxiv.org/abs/2510.05930 | not read |
| Sounds similar, differs | Coupled Flow Matching (GW between data and embeddings) | https://arxiv.org/abs/2510.23015 | abs |

---

## 7. Open verification items

- Whether PACE tunes α or other hyperparameters on held-out snapshots, and why some baselines (OT-CFM on Schiebinger2019) are so weak.
- Whether Scarvelis & Solomon's metric is learned from the same time points that evaluation holds out.
- The arXiv id of LOOM-CFM (2603.15279 came from a snippet, not a title page).
- Novelty of the low-pass/linear cost in E2: run searches on "minibatch OT in downsampled space" and "frequency-weighted OT coupling".
- Whether any paper selects an OT cost by held-out-marginal prediction with nested held-out times (about ten searches found none).
- The Lee, Kim & Ye curvature-minimisation paper and the Curly Flow Matching paper: cited here only through other papers' tables; ids not seen.
- Compute figures are rough: calibrate from your own CIFAR timings before approving any large-scale tier.
