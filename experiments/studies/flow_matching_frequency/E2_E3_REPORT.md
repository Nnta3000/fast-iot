# E2 toy — frequency-weighted W2

Synthetic Gaussian random fields; 5 seeds; 5,000 steps; MLP width 128; exact EMD pool 128/256.
The low/high/random/whitened costs are fixed linear maps; exact W2 is the quality metric at NFE 4.

## E2 gate at NFE 4

A low-pass arm is a win when it improves exact W2 over the same-pool pixel W2 by more than max(2 SEM, 5% of the pixel value) in at least 4/5 seeds.

| instance | arm | pool | exact W2 | vs pixel | threshold | wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| power64 | pixel_w2_128 | 128 | 7.6021 | +0.0000 | 0.3801 | 0/5 |
| power64 | pixel_w2_256 | 256 | 7.5956 | +0.0000 | 0.3798 | 0/5 |
| power64 | lowpass_c1_128 | 128 | 7.4171 | +0.1850 | 0.3801 | 0/5 |
| power64 | lowpass_c2_128 | 128 | 7.4976 | +0.1045 | 0.3801 | 0/5 |
| power64 | lowpass_c3_128 | 128 | 7.5882 | +0.0140 | 0.3801 | 0/5 |
| power64 | lowpass_c1_256 | 256 | 7.3887 | +0.2068 | 0.3798 | 0/5 |
| power64 | lowpass_c2_256 | 256 | 7.4976 | +0.0980 | 0.3798 | 0/5 |
| power64 | lowpass_c3_256 | 256 | 7.5922 | +0.0034 | 0.3798 | 0/5 |
| power64 | highpass_128 | 128 | 7.5867 | +0.0154 | 0.3801 | 0/5 |
| power64 | highpass_256 | 256 | 7.5851 | +0.0105 | 0.3798 | 0/5 |
| power64 | random_128 | 128 | 7.5417 | +0.0604 | 0.3801 | 0/5 |
| power64 | random_256 | 256 | 7.5320 | +0.0636 | 0.3798 | 0/5 |
| power64 | whitened_128 | 128 | 7.5978 | +0.0044 | 0.3801 | 0/5 |
| power64 | whitened_256 | 256 | 7.6054 | -0.0098 | 0.3798 | 0/5 |
| power256 | pixel_w2_128 | 128 | 18.5158 | +0.0000 | 0.9258 | 0/5 |
| power256 | pixel_w2_256 | 256 | 18.5005 | +0.0000 | 0.9250 | 0/5 |
| power256 | lowpass_c1_128 | 128 | 18.4560 | +0.0599 | 0.9258 | 0/5 |
| power256 | lowpass_c2_128 | 128 | 18.4802 | +0.0357 | 0.9258 | 0/5 |
| power256 | lowpass_c3_128 | 128 | 18.5261 | -0.0103 | 0.9258 | 0/5 |
| power256 | lowpass_c1_256 | 256 | 18.4228 | +0.0777 | 0.9250 | 0/5 |
| power256 | lowpass_c2_256 | 256 | 18.4680 | +0.0325 | 0.9250 | 0/5 |
| power256 | lowpass_c3_256 | 256 | 18.4892 | +0.0113 | 0.9250 | 0/5 |
| power256 | highpass_128 | 128 | 18.9218 | -0.4059 | 0.9258 | 0/5 |
| power256 | highpass_256 | 256 | 18.9248 | -0.4243 | 0.9250 | 0/5 |
| power256 | random_128 | 128 | 18.5512 | -0.0354 | 0.9258 | 0/5 |
| power256 | random_256 | 256 | 18.5054 | -0.0049 | 0.9250 | 0/5 |
| power256 | whitened_128 | 128 | 18.5176 | -0.0017 | 0.9258 | 0/5 |
| power256 | whitened_256 | 256 | 18.5095 | -0.0090 | 0.9250 | 0/5 |
| white64 | pixel_w2_128 | 128 | 8.6050 | +0.0000 | 0.4302 | 0/5 |
| white64 | pixel_w2_256 | 256 | 8.6167 | +0.0000 | 0.4308 | 0/5 |
| white64 | lowpass_c1_128 | 128 | 8.3900 | +0.2149 | 0.4302 | 0/5 |
| white64 | lowpass_c2_128 | 128 | 8.4917 | +0.1133 | 0.4302 | 0/5 |
| white64 | lowpass_c3_128 | 128 | 8.5759 | +0.0291 | 0.4302 | 0/5 |
| white64 | lowpass_c1_256 | 256 | 8.3853 | +0.2315 | 0.4308 | 0/5 |
| white64 | lowpass_c2_256 | 256 | 8.5193 | +0.0974 | 0.4308 | 0/5 |
| white64 | lowpass_c3_256 | 256 | 8.6021 | +0.0146 | 0.4308 | 0/5 |
| white64 | highpass_128 | 128 | 8.5297 | +0.0752 | 0.4302 | 0/5 |
| white64 | highpass_256 | 256 | 8.5576 | +0.0591 | 0.4308 | 0/5 |
| white64 | random_128 | 128 | 8.4998 | +0.1052 | 0.4302 | 0/5 |
| white64 | random_256 | 256 | 8.5153 | +0.1014 | 0.4308 | 0/5 |
| white64 | whitened_128 | 128 | 8.6063 | -0.0014 | 0.4302 | 0/5 |
| white64 | whitened_256 | 256 | 8.6172 | -0.0004 | 0.4308 | 0/5 |

**E2 outcome:** structured low-pass win = False; negative low-pass win = False. Gate FAIL.

## E3 rank diagnostics

| instance | diagnostic | Spearman vs exact W2 NFE4 |
| --- | --- | ---: |
| power64 | d1 | -0.454 |
| power64 | d2 | -0.433 |
| power64 | transport_cost | -0.689 |
| power256 | d1 | +0.018 |
| power256 | d2 | +0.309 |
| power256 | transport_cost | +0.486 |
| white64 | d1 | -0.464 |
| white64 | d2 | -0.433 |
| white64 | transport_cost | -0.986 |

**E3 outcome:** diagnostics beating transport by >0.10 in |Spearman|: none.


## Interpretation (added after the run)

- **E2 gate fails, and the negative case explains why.** Low-pass c1 improves exact W2 over pixel W2 by
  +0.185 (2.43%) on power64 pool128, +0.207 (2.72%) on power64 pool256, +0.060 (0.32%) / +0.078 (0.42%) on
  power256, and +0.215 (2.50%) / +0.232 (2.69%) on the **white-noise negative**. It wins >0 in 5/5 seeds
  everywhere; it never clears the 5% absolute-relative gate. The improvement is therefore not specific to the
  power-law spectrum: it is consistent with generic smoothing/dimension reduction (a lower effective dimension
  reduces distance concentration), exactly the caveat in the plan.
- High-pass and random-projection controls are much weaker than low-pass c1; whitened is neutral. The low-pass
  effect is real in direction but not a frequency-specific mechanism.
- **E3 gate fails.** Transport cost has the strongest rank relation with exact W2 NFE4 on power64
  (|rho|=0.689), power256 (0.486) and white64 (0.986). D1 is 0.454/0.018/0.464 and D2 is 0.433/0.309/0.433;
  neither beats transport by >0.10 in |Spearman|. The sign of the transport relation is not stable across
  instances (power64 −0.689, power256 +0.486), so even transport cost is not a portable directional predictor.
- **Outcome:** both gates fail. This is the controlled negative-result write-up for the toy tier; no CIFAR
  preliminary tier and no E1 were started.

## Cost and artefacts

- 225 runs = 3 instances × 15 arms × 5 seeds; 5,000 steps each; **5.25 h** of measured training on the
  4060 (mean 84 s/run, max 319 s/run).
- `plan.npz` and `samples.npz` are saved for every run; total output is about 252 MB.
- `E2_E3_PER_SEED.csv` has every per-seed, per-NFE metric.
