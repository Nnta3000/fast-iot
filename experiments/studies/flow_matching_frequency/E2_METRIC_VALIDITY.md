# E2/E3 metric validity (Task 0b)

All values at NFE 4. Generated files hold 512 samples; target covariance is analytic. For d=256, n=512 < 5d, so the largest available n is used. `wide` = fitted Gaussian vs N(0,target covariance).

## Dispersion and Bures by instance/arm

| instance | arm | dispersion | Bures | exact W2 | low band | high band |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| power64 | independent | 2.523 | 3.186 | 7.388 | 0.743 | 0.750 |
| power64 | pixel_w2_128 | 2.925 | 3.561 | 7.602 | 0.829 | 0.819 |
| power64 | pixel_w2_256 | 2.923 | 3.552 | 7.596 | 0.829 | 0.818 |
| power64 | lowpass_c1_128 | 2.699 | 3.427 | 7.417 | 0.828 | 0.736 |
| power64 | lowpass_c2_128 | 2.798 | 3.498 | 7.498 | 0.822 | 0.736 |
| power64 | lowpass_c3_128 | 2.902 | 3.538 | 7.588 | 0.822 | 0.793 |
| power64 | lowpass_c1_256 | 2.674 | 3.404 | 7.389 | 0.828 | 0.740 |
| power64 | lowpass_c2_256 | 2.815 | 3.518 | 7.498 | 0.828 | 0.720 |
| power64 | lowpass_c3_256 | 2.934 | 3.574 | 7.592 | 0.834 | 0.789 |
| power64 | highpass_128 | 2.770 | 3.336 | 7.587 | 0.762 | 0.929 |
| power64 | highpass_256 | 2.776 | 3.315 | 7.585 | 0.756 | 0.933 |
| power64 | random_128 | 2.826 | 3.492 | 7.542 | 0.813 | 0.792 |
| power64 | random_256 | 2.820 | 3.468 | 7.532 | 0.808 | 0.783 |
| power64 | whitened_128 | 2.902 | 3.534 | 7.598 | 0.821 | 0.820 |
| power64 | whitened_256 | 2.926 | 3.561 | 7.605 | 0.828 | 0.815 |
| power256 | independent | 7.883 | 11.604 | 18.821 | 0.786 | 1.677 |
| power256 | pixel_w2_128 | 7.333 | 11.026 | 18.516 | 0.702 | 1.506 |
| power256 | pixel_w2_256 | 7.336 | 11.029 | 18.500 | 0.704 | 1.492 |
| power256 | lowpass_c1_128 | 7.235 | 10.927 | 18.456 | 0.691 | 1.533 |
| power256 | lowpass_c2_128 | 7.307 | 11.008 | 18.480 | 0.702 | 1.509 |
| power256 | lowpass_c3_128 | 7.346 | 11.043 | 18.526 | 0.704 | 1.507 |
| power256 | lowpass_c1_256 | 7.228 | 10.913 | 18.423 | 0.691 | 1.497 |
| power256 | lowpass_c2_256 | 7.282 | 10.980 | 18.468 | 0.698 | 1.493 |
| power256 | lowpass_c3_256 | 7.306 | 10.992 | 18.489 | 0.701 | 1.433 |
| power256 | highpass_128 | 7.963 | 11.654 | 18.922 | 0.785 | 1.740 |
| power256 | highpass_256 | 7.988 | 11.678 | 18.925 | 0.789 | 1.747 |
| power256 | random_128 | 7.517 | 11.222 | 18.551 | 0.742 | 1.615 |
| power256 | random_256 | 7.500 | 11.195 | 18.505 | 0.743 | 1.598 |
| power256 | whitened_128 | 7.321 | 11.015 | 18.518 | 0.701 | 1.520 |
| power256 | whitened_256 | 7.338 | 11.024 | 18.509 | 0.703 | 1.475 |
| white64 | independent | 0.629 | 2.260 | 8.290 | 0.638 | 0.631 |
| white64 | pixel_w2_128 | 0.776 | 1.777 | 8.605 | 0.785 | 0.775 |
| white64 | pixel_w2_256 | 0.783 | 1.768 | 8.617 | 0.793 | 0.784 |
| white64 | lowpass_c1_128 | 0.678 | 2.142 | 8.390 | 1.008 | 0.625 |
| white64 | lowpass_c2_128 | 0.724 | 2.012 | 8.492 | 0.878 | 0.633 |
| white64 | lowpass_c3_128 | 0.764 | 1.835 | 8.576 | 0.797 | 0.711 |
| white64 | lowpass_c1_256 | 0.678 | 2.142 | 8.385 | 1.005 | 0.627 |
| white64 | lowpass_c2_256 | 0.736 | 2.006 | 8.519 | 0.922 | 0.633 |
| white64 | lowpass_c3_256 | 0.775 | 1.825 | 8.602 | 0.810 | 0.720 |
| white64 | highpass_128 | 0.743 | 1.922 | 8.530 | 0.641 | 0.818 |
| white64 | highpass_256 | 0.754 | 1.911 | 8.558 | 0.646 | 0.831 |
| white64 | random_128 | 0.730 | 2.001 | 8.500 | 0.739 | 0.732 |
| white64 | random_256 | 0.736 | 2.001 | 8.515 | 0.748 | 0.732 |
| white64 | whitened_128 | 0.776 | 1.793 | 8.606 | 0.787 | 0.776 |
| white64 | whitened_256 | 0.783 | 1.786 | 8.617 | 0.793 | 0.782 |

## E2 table on Bures

| instance | arm | Bures | vs pixel |
| --- | --- | ---: | ---: |
| power64 | lowpass_c1_256 | 3.404 | +0.148 |
| power64 | lowpass_c2_256 | 3.518 | +0.034 |
| power64 | highpass_256 | 3.315 | +0.237 |
| power64 | random_256 | 3.468 | +0.084 |
| power64 | whitened_256 | 3.561 | -0.009 |
| power256 | lowpass_c1_256 | 10.913 | +0.116 |
| power256 | lowpass_c2_256 | 10.980 | +0.049 |
| power256 | highpass_256 | 11.678 | -0.650 |
| power256 | random_256 | 11.195 | -0.166 |
| power256 | whitened_256 | 11.024 | +0.005 |
| white64 | lowpass_c1_256 | 2.142 | -0.374 |
| white64 | lowpass_c2_256 | 2.006 | -0.238 |
| white64 | highpass_256 | 1.911 | -0.144 |
| white64 | random_256 | 2.001 | -0.233 |
| white64 | whitened_256 | 1.786 | -0.019 |

## E3 rank correlations

| instance | diagnostic | all 15 | without independent (14) |
| --- | --- | ---: | ---: |
| power64 | d1/exact_w2 | -0.454 | -0.327 |
| power64 | d1/bures | -0.521 | -0.411 |
| power64 | d2/exact_w2 | -0.433 | +nan |
| power64 | d2/bures | -0.433 | +nan |
| power64 | transport_cost/exact_w2 | -0.689 | -0.618 |
| power64 | transport_cost/bures | -0.925 | -0.908 |
| power256 | d1/exact_w2 | +0.018 | -0.169 |
| power256 | d1/bures | +0.171 | +0.020 |
| power256 | d2/exact_w2 | +0.309 | +nan |
| power256 | d2/bures | +0.309 | +nan |
| power256 | transport_cost/exact_w2 | +0.486 | +0.380 |
| power256 | transport_cost/bures | +0.557 | +0.468 |
| white64 | d1/exact_w2 | -0.464 | -0.341 |
| white64 | d1/bures | +0.539 | +0.433 |
| white64 | d2/exact_w2 | -0.433 | +nan |
| white64 | d2/bures | +0.433 | +nan |
| white64 | transport_cost/exact_w2 | -0.986 | -0.982 |
| white64 | transport_cost/bures | +0.961 | +0.952 |

## Dispersion check

- power64 independent: dispersion 2.523, exact W2 7.388, Bures 3.186
- power64 pixel_w2_256: dispersion 2.923, exact W2 7.596, Bures 3.552
- power256 independent: dispersion 7.883, exact W2 18.821, Bures 11.604
- power256 pixel_w2_256: dispersion 7.336, exact W2 18.500, Bures 11.029
- white64 independent: dispersion 0.629, exact W2 8.290, Bures 2.260
- white64 pixel_w2_256: dispersion 0.783, exact W2 8.617, Bures 1.768

## Bottom line

- Exact W2 at n=512 can fall below the real–real floor for an under-dispersed generator: white64 independent
  has dispersion 0.629, exact W2 8.290, floor 9.109.
- On white64 the Bures metric reverses the exact-W2 ordering of independent and pixel W2 (independent 2.260 vs
  pixel 1.768), so the exact-W2 comparison there is a dispersion artefact.
- On power64 pixel W2 is worse than independent under both exact W2 (7.596 vs 7.388) and Bures (3.552 vs 3.186);
  that is not a dispersion artefact.
- Low-pass c1 improves Bures over pixel on power64/power256 (+0.148/+0.116), but loses on white64 (−0.374);
  high-pass also improves Bures on power64 (+0.237). The E2 control/negative requirement still fails.
- E3 is unchanged on Bures: transport cost is the strongest rank predictor (|rho| 0.925/0.557/0.961);
  D1 is 0.521/0.171/0.539 and D2 0.433/0.309/0.433. D2 is constant for exact plans without independent.
