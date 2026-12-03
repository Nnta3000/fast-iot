# Possible explorations: optimal transport, inverse OT and flow matching

**Status:** draft for discussion, December 2026. Nothing below has been run. All thresholds are
placeholders to be frozen after calibration (Section 7), not before.

## 0. Context and scope

### 0.1 What is closed

- **Flow-matching coupling.** Adding a learned or model-aligned cost to the coupling was tested in
  Level 0 Section 4 (4 instances, 14 arms, 5 seeds, frozen rule at NFE 4). It gave no credited gain.
- **Exact inverse OT as a route to generalising correspondences.** Tried and inconclusive.
- **CIFAR-10.** W2 coupling beat independent coupling by about 90, 18 and 5 FID at 2, 4 and 8 steps.
  `mac_full` and `teacher_routed_ot` did not beat W2.
- **The cost-learning arms.** In the setting that was run, every modification of the cost did worse
  than the full L2 OT plan. This is the observation that motivates E2 and E3.

### 0.2 What the closed cost-learning run actually did (correction)

The code did **not** implement the inverse-OT/regret objective that an earlier reconstruction
described. What ran was **plan-weighted MAC-error cost learning**.

Cost families, both starting exactly at squared Euclidean:

$$
c_\theta(z,x)=\|Az-Bx\|^2
\quad\text{or}\quad
c_\theta(z,x)=\|\phi_\theta(z)-\psi_\theta(x)\|^2,
$$

where the second family is a pair of residual MLPs initialised to the identity. The plan is a
differentiable log-domain Sinkhorn on the $128\times128$ pool:

$$
\pi_\theta=\operatorname{Sinkhorn}\big(c_\theta;\ \varepsilon=0.1\text{ (relative)},\ 50\text{ unrolled iterations}\big).
$$

The error matrix uses the EMA model $\bar v$ under stop-gradient:

$$
E_{ij}=\frac12\left(
\|\bar v(z_i,0)-(x_j-z_i)\|^2+
\|\bar v(x_j,1)-(x_j-z_i)\|^2
\right),
\qquad
E^{\mathrm{norm}}=\frac{E-\operatorname{mean}(E)}{\operatorname{std}(E)}.
$$

Only the plan carries gradient into the cost:

$$
\mathcal L_{\mathrm{cost}}(\theta)
=\langle \pi_\theta,E^{\mathrm{norm}}\rangle
+p\,\mathcal P(\theta),
\qquad p\in\{10^{-3},10^{-2}\}.
$$

For the linear family, $\mathcal P=\|A-I\|^2+\|B-I\|^2$. For the MLP family, $\mathcal P$ is the
mean squared residual of the embeddings from identity; it is not a parameter-space distance.

The flow step draws 256 rows $i$ with replacement from the 128-row plan, draws
$j\sim\pi_\theta(\cdot\mid i)$, and trains the flow loss on those pairs. The plan is detached for
this step. Adam with learning rate $10^{-3}$.

The control is the same MLP cost with the entries of $E$ randomly permuted at each step.

MAC itself is separate. Candidates are the $B$ base pairs: random pairs for plain MAC, exact W2 pairs
for `batchOT_mac_topk`. The lowest-error 30% of pairs (76 of 256) get weight $1+\lambda$ with
$\lambda\in\{0.02,0.08\}$; the loss is a weighted mean normalised by the sum of weights; there is a
32-step random warm-up. MAC alone does not touch the cost.

E1 is unaffected by this correction: its supervisor is the held-out cloud, not the model's error.
The collapse to degenerate costs observed in the earlier inverse-OT project is a different setting and
should not be carried over to this run.

**What this means.**

- There was no target plan $\hat\pi$ and no $\mathrm{OT}_{c_\theta}$ term. $E^{\mathrm{norm}}$ is a
  cost/error matrix, not a doubly stochastic plan. If $c_\theta$ were unrestricted, minimising
  $\langle\pi_\theta,E^{\mathrm{norm}}\rangle$ would put the plan on the OT plan under $E^{\mathrm{norm}}$
  itself; the restricted families can only approximate that.
- The diagnostics show drift and low agreement with the W2 plan, but not a collapse: plan entropy
  stayed around 0.81 (normalised by $\log 128^2$), and distinct partners around 0.42–0.44.
  "Degenerate solutions" is an interpretation, not a measured fact.
- The self-referential loop is real: the current model defines $E$, the cost reshapes the plan, and
  the plan trains the model. The permuted-$E$ control also gave no gain, so there is no evidence the
  learned cost found useful structure.
- The observation that every cost modification did worse than full L2 OT supports a **narrow**
  claim: within these cost families, started at Euclidean and driven by a model-error signal at pool
  128, none beat W2. It does not show that no learned cost can beat W2, and it does not test inverse
  OT. On the toys, an independent-versus-best gap that small makes the design a weak test even of the
  narrow claim; the 0.05 threshold was part of the problem.

The genuine inverse-OT objective is therefore **untested**. It is

$$
\mathcal L_{\mathrm{iOT}}(\theta)
=\langle c_\theta,\hat\pi\rangle
-\mathrm{OT}_{c_\theta}
+p\,\|\theta-\theta_0\|^2,
\qquad
\mathrm{OT}_{c_\theta}=\min_{\pi\in\Pi(\rho_z,\rho_x)}\langle c_\theta,\pi\rangle,
$$

with a legitimate target plan $\hat\pi$ (for example from top-$k$ MAC pairs) and the same entropic
solver for both terms. It should not be run unless something suggests W2 is not simply the best cost
here.

### 0.3 What this document does

It lists four explorations that remain open. For each it states the exact object being optimised or
measured, what is already published, where the gap is, and a three-tier test plan (toy,
preliminary, large scale). Each tier has a go/no-go gate, so a negative result stops the exploration
early.

### 0.4 Explicitly out of scope

Exact inverse OT as a generalisation objective, the R\* score (found uninformative), photomosaic, and
the multi-omics, matching-market and morphing applications (each would restart the "what is the
objective" problem).

## 1. Summary of the explorations

| ID | Question | Prior-art density | Expected cost to a first answer | Priority |
|---|---|---|---|---|
| E1 | Does selecting a low-parameter OT cost by held-out-marginal prediction beat standardised-Euclidean, constructed-metric and OT-interpolation baselines for snapshot coupling? | High (PACE, Scarvelis–Solomon, reference-fitting line) | Toy: days. Preliminary: about a week. | 2 |
| E2 | Does a fixed linear, frequency-weighted W2 cost (e.g. low-pass) improve noise-to-image coupling over pixel W2 at 1–4 steps? | Low for the cost itself; adjacent work on priors | Toy: 1–2 days. Preliminary: about a week of GPU. | 1 |
| E3 | If transport cost does not predict few-step quality, which coupling statistic does? | Low to moderate (very recent theory, no predictive diagnostic found) | Toy: days, no retraining. | 1 (cheap, runs on existing artefacts) |
| E4 | Side tracks: pool-size sweep for `teacher_routed_ot`, MAC on Shortcut models with an $r=0$ control, Brenier gradient-field test | Pool sweep: precedent exists. MAC/Shortcut: open. | Varies | 3 |

Suggested order: E3 on existing artefacts, then E2, then decide on E1.

## 2. Corrections to earlier statements

1. **Metric Flow Matching** constructs a data-dependent metric (LAND or RBF type) and then learns
   interpolants under it. It does not learn the metric from snapshots or select it by held-out error,
   and it leaves the pairing fixed. The earlier description was too loose.
2. **A "σ-only tuning" control is empty for exact OT**, because a global cost scale does not change an
   unregularised plan. It matters only with entropic regularisation. The meaningful trivial baseline
   is the fixed diagonal metric implied by standardisation or whitening.
3. **The frozen threshold in Level 0 Section 4 (0.05)** was as large as the whole
   independent-to-best gap on checkerboard4 w16 (0.052). Every future threshold must be calibrated
   against the gap it is meant to detect (Section 7).
4. **"Held-out error was what was missing" applies to E1, not to the CIFAR arms.** The CIFAR arms
   (`mac_full`, `teacher_routed_ot`) did not learn a cost at all. The toy learned-cost arm used a
   model-error signal, not a held-out cloud.

## 3. E1. Held-out-selected OT cost for snapshot coupling

**Setting.** Population snapshots at times $t_1<\dots<t_K$ with no cross-time correspondence
(single-cell, particle tracking). OT couples consecutive snapshots, the coupling feeds flow matching
or displacement interpolation, and the cost is normally squared Euclidean in a chosen embedding.

**Idea.** Parametrise the cost with few parameters and choose them by predicting a held-out time
point. The held-out error is an external signal the cost does not optimise directly, which is what
was missing in the toy cost-learning loop. It was *not* missing in the CIFAR arms, because those did
not learn a cost.

For consecutive snapshots $\rho_t,\rho_{t+1}$ and a cost $c_\theta$, the plan and the one-step map are

$$
\pi_t^\theta
=\arg\min_{\pi\in\Pi(\rho_t,\rho_{t+1})}\langle c_\theta,\pi\rangle,
\qquad
T_t^\theta(x)=\mathbb E_{\pi_t^\theta}[\,y\mid x\,].
$$

The two-step prediction and the held-out loss are

$$
\hat\rho_{t+2}(\theta)=(T_{t+1}^\theta\circ T_t^\theta)_\#\rho_t,
\qquad
\mathcal L_{\mathrm{hold}}(\theta)
=W_2^2\big(\hat\rho_{t+2}(\theta),\rho_{t+2}\big).
$$

Select $\theta^\star=\arg\min_\theta\mathcal L_{\mathrm{hold}}(\theta)$ by a derivative-free outer
loop (CMA-ES or Bayesian optimisation), so no gradient through the plan is needed. Select on held-out
time $A$ and report on a different held-out time $B$ (and the reverse).

**Cost ladder** (each rung adds parameters):

1. Standardised Euclidean, with fixed diagonal weights from preprocessing:
   $c_1(x,y)=\sum_i w_i(y_i-x_i)^2$.
2. Learned diagonal metric: $c_2(x,y)=\sum_i \theta_i(y_i-x_i)^2$.
3. Learned Mahalanobis metric:
   $c_3(x,y)=(y-x)^\top A(y-x)$, $A\succ0$ (Cholesky parameterisation).
4. Mahalanobis plus linear drift:
   $c_4(x,y)=\|y-x-\Delta t\,Bx\|_A^2$, $A\succ0$.

Rung 4 is the entropic-OT-with-OU-reference formulation. It is included because it is published; it
is not the novel part.

**Prior art.**

- Learned metric from snapshots, self-consistency objective plus a regulariser to avoid collapse:
  Scarvelis & Solomon. Not selected by held-out error; the metric appears to be learned from all time
  points while evaluation drops some (verify).
- Constructed anisotropic metric used to refine the OT coupling, with held-out snapshot evaluation:
  PACE (2026). Closest competitor. The metric comes from local PCA of neighbours with one strength
  parameter $\alpha$. Whether $\alpha$ is tuned on held-out data is not stated in what was available.
  Some baseline numbers look unusually weak (OT-CFM on Schiebinger2019), so its headline gains need
  careful reading.
- Reference-process fitting as ground-cost learning and inverse OT, with OU or neural drift families:
  Zhang; Shen–Berlinghieri–Broderick; mvOU Schrödinger bridges; APPEX. Rung 4 is essentially covered.
  These papers note non-identifiability of non-conservative drift from snapshots.
- Metric or Lagrangian priors that are constructed or chosen, not selected by held-out error:
  Metric Flow Matching, MIOFlow, NLSB, CLSB.
- Hard baseline: plain interpolation of the OT map between consecutive snapshots
  ("OT-Interpolate"; Cell-MNN paper).

**Gap.** No controlled study was found that (i) selects a low-parameter OT cost ladder by
held-out-marginal prediction, (ii) uses nested held-out times so that selection and reporting differ,
(iii) includes a same-parameter-count random-metric control, and (iv) has synthetic ground truth with
a known metric plus an isotropic null case. Absence from about ten searches is not proof of absence.

**Honest framing.** A rigorous evaluation of *whether learning the cost helps at all*, not a new
method. PACE already occupies "better cost, better coupling".

**Hypotheses and criteria (placeholders).**

- H1: on synthetic anisotropic data, rung 2 or 3 beats standardised Euclidean in held-out W2 and
  recovers the true metric's eigendirections.
- H1-null: on isotropic synthetic data, learned costs match standardised Euclidean (no harm).
- H2: on real data, the best rung beats the best of {standardised Euclidean, PACE-style constructed
  metric, OT-Interpolate} on a *different* held-out time from the one used for selection.
- Stop rule: if H1-null fails (the learned cost hurts under the null), or H2 fails in at least 3 of 5
  seeds on reported times, stop.

**Risks.** Identifiability (marginals do not fix the cost); noisy held-out error with only five time
points; selection noise (hence nested times); degenerate costs (monitor eigenvalue ranges, keep the
parameter count small); PACE may already be stronger.

**Plan.**

*Toy tier (days, CPU or the 4060).*

- Data: simulate particles under an SDE with known anisotropic diffusion and drift in $d=2,5,10$,
  with $K=6$–$8$ snapshots and 500–2000 points each. Include an isotropic, no-drift null and a case
  with an uninformative nuisance coordinate of large variance.
- Arms: standardised Euclidean; learned diagonal; learned Mahalanobis; Mahalanobis plus linear drift;
  random metric with matched parameter count; PACE-style local-PCA metric (re-implemented);
  OT-Interpolate. Entropic $\varepsilon$ tuned identically for every arm that uses it.
- Selection on held-out time $A$, reporting on held-out time $B$ (and the reverse). Five seeds.
- Metrics: held-out W1 and W2, MMD, plan agreement with the true coupling, eigenvector alignment
  with the true metric.
- Gate: H1 and H1-null both pass. Otherwise stop.

*Preliminary tier (about a week).*

- Datasets: embryoid body in 5D PCA with leave-one-out over $t_1,t_2,t_3$ (the TrajectoryNet protocol),
  plus the 2D benchmarks used by PACE (Ocean, two-branch) for cross-checking.
- Add a small neural flow-matching stage on top of the best coupling to check that conclusions survive
  the extra approximation.
- Compare against published numbers only when the protocol matches exactly (papers use leave-one-out,
  leave-two-out and leave-particles-out).
- Gate: H2 passes on the nested held-out time in at least 3 of 5 seeds.

*Large-scale tier.*

- 50D and 100D PCA (iPSC-Liu, Schiebinger2019, CITE and Multiome splits), running the released PACE
  code as a baseline.
- Study dimension scaling: distance concentration may make parameter-rich costs unlearnable. Report
  how many parameters the held-out signal can support.
- Gate: a result that survives against PACE and OT-Interpolate on at least two datasets, or a clean
  negative.

## 4. E2. Fixed linear (frequency-weighted) cost for noise-to-image coupling

**Setting.** Flow matching pairs Gaussian noise $z$ with images $x$. Minibatch or large-pool W2 in
pixel space gave large few-step gains on CIFAR-10, but pixel distance in $d=3072$ may be a weak
similarity measure.

**Obstacle with encoder costs.** A nonlinear pretrained encoder cannot be applied to $z$ (features of
noise are meaningless), so $\|E(z)-E(x)\|^2$ is undefined. A projected variant
$\|z-PE(x)\|^2$ depends on an arbitrary $P$. A latent-space flow changes the model, not only the
coupling.

**Idea.** Use costs that *are* defined for noise: linear maps. For a linear filter $L$,

$$
\pi_L
=\arg\min_{\pi\in\Pi(\rho_z,\rho_x)}\int\|L(z-x)\|^2\,d\pi
=\arg\min_{\pi\in\Pi(\rho_z,\rho_x)}\int (z-x)^\top L^\top L\,(z-x)\,d\pi.
$$

$L$ is a low-pass filter: it keeps the large-scale structure of an image (its low spatial
frequencies) and discards fine detail. Then $L^\top L$ is a fixed positive matrix, the same kind of
cost as E1's $A_\theta$ but chosen by hand.

**Why this formula.**

- Natural images carry most of their energy at low frequencies.
- In 3072 dimensions, plain pixel distances between random pairs are all nearly equal, so the OT plan
  has little to choose between.
- Filtering first removes the many uninformative high-frequency directions. The plan then pairs noise
  and images by coarse layout, and fine detail is paired randomly.

**Controls.** High-pass (it should not help), a random projection of the same rank (is it about
frequency?), and $L=I$ (plain W2).

**Prior art.**

- Minibatch and global OT coupling: Multisample FM and OT-CFM (concurrent origins); LOOM-CFM (id
  unverified); large Sinkhorn couplings; semidiscrete FM; AlignFlow; scaling online OT minibatches.
- Closest in spirit: "Designing OT Flows" (2026). It does not change the cost. It replaces the prior
  with a low-frequency projection of the data so that the identity pairing is OT-optimal, with large
  few-step gains on CIFAR-10. Its ablation shows OT-optimality is necessary but not sufficient (random
  masks are 100% OT-identity yet give FID above 200).
- OT-FM already appears as a baseline in an autoencoder latent space there, so "W2 in a latent space"
  exists but is not isolated against pixel W2 on the same dataset.
- Coupling cost versus routing: "Beyond Transport Cost".
- Distance concentration in high dimension reducing cost contrast: PACE appendix.
- Similar-sounding but different: Coupled Flow Matching (Gromov–Wasserstein between data and
  embeddings, for controllable latents).

**Gap.** No paper was found using a frequency-weighted or other linear-weighted *cost* for the
noise-to-data coupling. Novelty is unchecked: run two more searches ("minibatch OT downsampled
space", "low-pass cost coupling") before investing.

**Hypotheses and criteria (placeholders).**

- H1: low-pass W2 gives lower FID than pixel W2 at 2 and 4 steps, with matched pool size and training
  budget.
- H1-control: high-pass and random-projection costs are not better than pixel W2 (otherwise the
  effect is not about low frequencies).
- Interpretation caveat: the low-pass cost leaves high-frequency pairing random, so improvements may
  come from reduced distance concentration, not from "semantics".

**Risks.** Gains may be absorbed by the pool-size effect (a lower-dimensional cost may simply behave
like a larger effective pool); the benefit may vanish at 8+ steps (expected); effect sizes small
relative to FID seed noise.

**Plan.**

*Toy tier (1–2 days, 4060).*

- Data: synthetic Gaussian random fields with power-law spectrum at $d=64$–$256$ (a controllable
  stand-in for natural images), plus a mixture with spectrum-independent structure as a negative case.
- MLP flows, NFE 1–8, arms: independent, pixel W2, low-pass W2 at several cutoffs, high-pass, random
  projection, whitened. Metrics: curvature, exact W2 to the data, sliced and exact distance of
  generated samples to the target, five seeds.
- Gate: low-pass beats pixel W2 on at least one spectrum-structured instance and not on the negative
  case.

*Preliminary tier (about a week).*

- CIFAR-10 short runs, with an early-stage protocol like the 10%-of-training checkpoint used by the
  Designing OT Flows $\alpha$ sweep. FID at NFE 2 and 4, two seeds, pool sizes 128 and 1024 to separate
  the cost effect from the pool effect.
- Gate: a consistent FID gain over pixel W2 at equal pool size in both seeds, with controls behaving
  as predicted.

*Large-scale tier.*

- Full-length CIFAR-10 (reference: Designing OT Flows reports roughly 28 h per 400k-step run on an
  A5000-equivalent, as an upper cost reference), three seeds, NFE 1, 2, 4, 8, adding cutoff sweep and
  pool-size sweep. Optionally a latent-space replication.
- Compare to published numbers only for the same architecture and recipe.

## 5. E3. Measure the coupling, don't build one

**Motivation.** Several arms improved one measure (in-support fraction) but worsened another (exact
W2). So "lower transport cost" does not tell us which coupling gives better few-step samples. We want
a number $D(\pi)$, computed from a coupling, that does.

**Test.** Over many couplings $\pi_1,\dots,\pi_K$ (different pool sizes, regularisation, costs), compare
how well each score rank-predicts the quality of the flow trained on it:

$$
\rho_D=\operatorname{Spearman}\big(D(\pi_k),\ \mathrm{FID}_{\mathrm{NFE}=4}(\pi_k)\big)
\quad\text{versus}\quad
\rho_{\mathrm{cost}}=\operatorname{Spearman}\big(\mathbb E_{\pi_k}\|x-z\|^2,\ \mathrm{FID}_{\mathrm{NFE}=4}(\pi_k)\big).
$$

The idea works only if $|\rho_D|>|\rho_{\mathrm{cost}}|$, with $K$ large enough for a rank
correlation to mean something (15 or more).

**Candidate scores.**

$$
D_1(\pi)=\mathbb E_{t,\,x_t}\ \operatorname{Tr}\operatorname{Cov}_\pi\big(x-z\ \big|\ x_t,t\big).
$$

At a point $x_t$ and time $t$, several different pairs $(z,x)$ can pass through the same point with
different velocities $x-z$. The best the network can do is predict their average, so the spread of
those velocities (the conditional variance) is the loss no network can remove. $D_1=0$ means the paths
do not cross; larger $D_1$ means more crossing.

$$
D_2(\pi)=W_2^2\Big(\big(\mathbb E_\pi[x\mid z]\big)_\#\,\mathcal N(0,I),\ p_{\mathrm{data}}\Big).
$$

Take a single Euler step from noise $z$: it lands at $\mathbb E_\pi[x\mid z]$, the average partner of
$z$ under $\pi$. $D_2$ measures how far the distribution of those landing points is from the data. It
is the error of a one-step sampler with a perfect network.

**Other candidate diagnostics.**

- Conditional velocity-target variance at fixed $(t,x)$, as in the target-uncertainty quantity analysed
  by Chen & Levine.
- Routing disagreement with the OT plan (semidiscrete or exact), per Beyond Transport Cost.
- Curvature of the learned trajectories, per Lee et al. and Designing OT Flows.
- Loss on W2-coupled pairs (Part A).
- Plan statistics from Section 4 of Level 0: distinct-partner fraction, entropy, occupancy per region.

**Concrete input.** The $E$-weighted plan $\pi_\theta$ from the closed cost-learning run is a coupling
family that can be scored with $D_1$ and $D_2$ without retraining anything.

**Caveats.** Both scores need conditional averages that are hard to estimate in high dimension, so the
practical estimator is a research problem. $D$ may turn out trivial or negative, and it only counts as
new if it is computable before or early in training.

**Plan.**

*Toy tier (days, no retraining).*

- Recompute all diagnostics from the saved plans and sample clouds of the 281 Level 0 Section 4 runs.
  Check whether any diagnostic ranks the arms by in-support fraction, coverage and exact W2 at NFE 4
  better than transport cost does.
- Gate: a diagnostic with a clear, seed-stable rank relation. Otherwise report a negative and stop.

*Preliminary tier.*

- Extend the toy grid to 15–30 couplings by varying $\varepsilon$, pool size and cost (including E2's
  costs), then correlate with NFE 2 and 4 quality, with leave-one-family-out validation so a
  diagnostic is not fitted to one family.

*Large-scale tier.*

- On CIFAR-10, compute diagnostics on existing checkpoints and on new short runs, and test whether the
  diagnostic chooses the better of two *unseen* couplings. This is the decisive test.

## 6. E4. Side tracks

**E4a. Pool-size sweep for `teacher_routed_ot` (prepared, about 8.6 GPU-hours).** The plain-W2 pool
sweep has precedent (large Sinkhorn couplings, semidiscrete FM, scaling online OT minibatches). The
open part is only whether teacher-routed OT recovers once it is no longer starved at pool 128. Run it
only if you want that arm closed; its value rises if the E3 grid reuses the same runs.

**E4b. MAC on Shortcut models with an $r=0$ control (Level 2).** The weight is

$$
w=1+r\cdot\mathbf 1[\text{low-error pair}],
$$

with the paper's setting $r=0.02$. The control is $r=0$: the same code with no reweighting. It tests
whether any gain comes from the selection rule or from some other part of the training recipe. It
would run inside a Shortcut-model loss, where MAC's gains were reported. The MAC paper's gains are on
Shortcut models and it reports no $r=0$ control; plain flow-matching gains are about 1 FID or less.
Requires frozen thresholds including the control and a cost estimate before approval. Not approved.

**E4c. Brenier gradient-field test.** A map is an OT (Brenier) map only if its velocity field is a
gradient, so the Jacobian should be symmetric. Test the antisymmetric part of $\partial_x v$ at $t=0$
for flows trained under independent versus W2 coupling, first on 2D toys, then via Jacobian-vector
products on a small image model:

$$
\frac{\|J_v-J_v^\top\|_F}{\|J_v\|_F}=0
\quad\text{for a gradient field.}
$$

The measured value is how far a trained flow is from being an OT map. Modest on its own but cheap and
theory-clean; it also connects to E3 as a candidate diagnostic.

**One-line comparison.**

| | cost | who sets it | signal that judges it |
|---|---|---|---|
| Tried | learned $c_\theta$ | the model's own flow error | none outside the loop |
| E1 | learned $c_\theta$ | held-out cloud $\hat\rho_{t_3}$ | the data itself |
| E2 | fixed $\|L(z-x)\|^2$ | you (frequency prior) | final FID |
| E3 | none | n/a | rank correlation with FID |

## 7. Cross-cutting protocol

1. **Calibrate before freezing.** For each instance, measure the gap between the weakest and strongest
   baselines and the seed SEM, then set the detection threshold well below the gap (the 0.05 rule was
   as large as the gap it had to detect).
2. **Freeze in advance:** arms, controls, metrics, thresholds, seeds, held-out times, stopping rule,
   and which results are labelled EXPLORATORY.
3. **Nested selection.** Anything tuned on a held-out time or validation signal is reported on a
   different one.
4. **Mandatory controls:** independent coupling; best simple baseline; a random or irrelevant variant
   with the same parameter count; a null instance where no gain is expected.
5. **Report two metrics that can disagree** (as the in-support fraction and exact W2 did). A claim
   needs both, or an explicit statement of the trade-off.
6. **Recompute from records,** never from summaries. Keep temperatures and regularisers scale-free.
   Watch for degenerate costs (eigenvalue ranges, plan entropy, distinct partners).
7. **State the scope** with every result (plain flow matching, NFE range, toy or real, number of
   seeds). Shortcut-model claims stay untested unless E4b is run.
8. **No single-seed or capped runs as results.**

## 8. Order and decision gates

1. **E3 toy tier** (days, no new training). Gate: any diagnostic that beats transport cost.
2. **E2 toy tier** (1–2 days) after two more novelty searches. Gate: low-pass beats pixel W2 on
   spectrum-structured data and not on the negative case.
3. **E2 preliminary tier**, reusing E3's diagnostics on the new couplings.
4. **E1 toy tier** only if you want the evaluation-study framing. Gate: H1 and H1-null.
5. E4 items on request.

If E2 and E3 both fail at their toy gates, the remaining defensible output is the negative-result
write-up: no headroom for model-aligned or learned couplings over W2 in plain flow matching at
$\le 8$ steps, plus the controlled evidence for why.

## 9. References

Links are arXiv abstract pages unless marked.

### Snapshot coupling, trajectory inference, learned costs (E1)

| Role | Paper | Link |
|---|---|---|
| Origin (OT for snapshots) | Schiebinger et al., Waddington-OT, *Cell* 2019 | https://doi.org/10.1016/j.cell.2019.01.006 (no arXiv) |
| Theory | Lavenant et al., Toward a mathematical theory of trajectory inference | https://arxiv.org/abs/2102.09204 |
| Identifiability limits | Weinreb et al., Fundamental limits on dynamic inference from single-cell snapshots, *PNAS* 2018 | (journal) |
| Protocol and baseline | Tong et al., TrajectoryNet | https://arxiv.org/abs/2002.04461 |
| Close method | Scarvelis & Solomon, Riemannian metric learning via OT | https://arxiv.org/abs/2205.09244 |
| Close method (closest competitor) | PACE: geometry-aware bridge transport | https://arxiv.org/abs/2605.18587 |
| Close method | Zhang, Joint trajectory and network inference via reference fitting | https://arxiv.org/abs/2409.06879 |
| Close method | Shen, Berlinghieri, Broderick, Multi-marginal Schrödinger bridges with iterative reference refinement | https://arxiv.org/abs/2408.06277 |
| Close method | Learning non-equilibrium diffusions with Schrödinger bridges (mvOU reference) | https://arxiv.org/abs/2505.16644 |
| Close method | APPEX: drift, diffusion and causal structure from snapshots | https://arxiv.org/abs/2410.22729 |
| Related theory | Gu, Chien, Greenewald, Partially observed trajectory inference | https://arxiv.org/abs/2406.07475 |
| Metric or Lagrangian priors | Metric Flow Matching | https://arxiv.org/abs/2405.14780 |
| | MIOFlow | https://arxiv.org/abs/2206.14928 |
| | Neural Lagrangian Schrödinger bridge | https://arxiv.org/abs/2204.04853 |
| | Correlational Lagrangian Schrödinger bridge | https://arxiv.org/abs/2402.10227 |
| Baseline | Cell-MNN / explicit single-cell dynamics (introduces "OT-Interpolate" benchmark) | https://arxiv.org/abs/2510.02903 |
| Protocol survey | Wasserstein Lagrangian residuals (lists LPO, L1O, L2O protocols) | https://arxiv.org/abs/2610.03679 |
| Other single-cell FM | Multi-marginal FM with adversarially learnt interpolants | https://arxiv.org/abs/2510.01159 |
| Other single-cell FM | Lagrangian Flow Matching | https://arxiv.org/abs/2605.15419 |
| Other single-cell FM | Neural Wasserstein Splines | https://arxiv.org/abs/2610.19878 |

### Coupling in flow matching (E2, E3, E4)

| Role | Paper | Link |
|---|---|---|
| Origin (concurrent) | Pooladian et al., Multisample Flow Matching | https://arxiv.org/abs/2304.14772 |
| Origin (concurrent) | Tong et al., Conditional flow matching / OT-CFM | https://arxiv.org/abs/2302.00482 |
| Scaling couplings | Zhang et al., On fitting flow models with large Sinkhorn couplings | https://arxiv.org/abs/2506.05526 |
| Scaling couplings | Mousavi-Hosseini et al., Flow matching with semidiscrete couplings | https://arxiv.org/abs/2509.25519 |
| Scaling couplings | Chen & Levine, Scaling online OT minibatches for flow matching | https://arxiv.org/abs/2610.18838 |
| Global assignment | AlignFlow (semidiscrete OT) | https://arxiv.org/abs/2510.15038 |
| Global assignment | LOOM-CFM (id from snippet) | https://arxiv.org/abs/2603.15279 |
| Model-aligned | Lin, Yao, Liu, Beyond OT: model-aligned coupling (MAC) | https://arxiv.org/abs/2505.23346 |
| Structured prior | Malnick et al., Designing optimal transport flows | https://arxiv.org/abs/2606.04092 |
| Cost versus routing | Beyond Transport Cost: routing differences between FM and OT | https://arxiv.org/abs/2610.05921 |
| Theory | Boïté, Delon, Nadjahi, Expected batch OT plans | https://arxiv.org/abs/2605.12174 |
| Theory | Chambolle & Hertrich, Limit points of reflow with minibatch OT | https://arxiv.org/abs/2608.07042 |
| Conditional setting | Cheng & Schwing, The curse of conditions (C2OT) | https://arxiv.org/abs/2503.10636 |
| Anisotropic noise | Carré du champ flow matching | https://arxiv.org/abs/2510.05930 |
| Sounds similar, differs | Coupled Flow Matching (GW between data and embeddings) | https://arxiv.org/abs/2510.23015 |

## 10. Open questions

- Does PACE tune $\alpha$ or other hyperparameters on held-out snapshots, and why are some baselines
  (OT-CFM on Schiebinger2019) so weak?
- Is Scarvelis & Solomon's metric learned from the same time points that evaluation holds out?
- What is the arXiv id of LOOM-CFM? `2603.15279` came from a snippet, not a title page.
- Is the low-pass/linear cost in E2 novel? Run searches on "minibatch OT in downsampled space" and
  "frequency-weighted OT coupling".
- Has any paper selected an OT cost by held-out-marginal prediction with nested held-out times? About
  ten searches found none.
- The Lee, Kim & Ye curvature-minimisation paper and the Curly Flow Matching paper are cited here only
  through other papers' tables; their ids have not been checked.
- Compute figures are rough: calibrate from your own CIFAR timings before approving any large-scale
  tier.
- How should $D_1$ and $D_2$ be estimated in high dimension, and are they computable before or early
  in training?
