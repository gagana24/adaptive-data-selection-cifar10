# Improved variants vs. originals

Same seeds (0, 1, 2), same initial sets, candidates and initialisations as the original runs, so all differences are paired. All variants tried are listed.

| Method | seeds | Final acc | Final macro-F1 | AULC acc | Minority recall | Sel. time (s) |
|---|---|---|---|---|---|---|
| Random | 3 | 69.61 ± 0.09 | 69.22 ± 0.20 | 61.59 ± 0.38 | 66.98 ± 0.76 | 0.0 |
| Entropy (MC) | 3 | 67.49 ± 0.26 | 67.30 ± 0.22 | 59.86 ± 0.31 | 64.43 ± 0.67 | 21.2 |
| BALD (MC dropout) | 3 | 69.68 ± 0.24 | 69.31 ± 0.24 | 61.96 ± 0.64 | 67.83 ± 1.11 | 19.6 |
| BALD, T=20 | 3 | 69.55 ± 0.62 | 69.15 ± 0.76 | 61.88 ± 0.74 | 67.75 ± 1.71 | 39.5 |
| BADGE | 3 | 70.00 ± 0.39 | 69.80 ± 0.42 | 61.46 ± 0.59 | 68.18 ± 0.24 | 8.4 |
| Class-Balanced BADGE | 3 | 69.25 ± 0.40 | 68.92 ± 0.33 | 61.74 ± 0.30 | 68.09 ± 0.53 | 2.3 |
| CB-BADGE v2 (post-batch target) | 3 | 69.32 ± 0.35 | 68.98 ± 0.39 | 61.84 ± 0.44 | 68.35 ± 0.52 | 3.0 |
| CB-BADGE v3 (+ difficulty weights) | 3 | 69.94 ± 0.52 | 69.73 ± 0.50 | 61.76 ± 0.69 | 69.67 ± 0.91 | 2.4 |

## Paired differences (pp, per seed)

| A − B | Δ final acc | Δ AULC | Δ minority recall |
|---|---|---|---|
| BALD, T=20 − BALD (MC dropout) | -0.62, +0.68, -0.44 (mean -0.13, mixed) | -0.27, +0.44, -0.44 (mean -0.09, mixed) | -0.74, +1.00, -0.48 (mean -0.07, mixed) |
| BALD, T=20 − Entropy (MC) | +2.13, +2.56, +1.49 (mean +2.06, consistent) | +2.70, +1.99, +1.37 (mean +2.02, consistent) | +2.48, +5.10, +2.38 (mean +3.32, consistent) |
| BALD, T=20 − Random | -0.19, +0.66, -0.64 (mean -0.06, mixed) | +0.48, +0.66, -0.29 (mean +0.28, mixed) | +0.94, +1.94, -0.56 (mean +0.77, mixed) |
| CB-BADGE v2 (post-batch target) − Class-Balanced BADGE | +0.71, +0.01, -0.52 (mean +0.07, mixed) | +0.25, +0.17, -0.11 (mean +0.10, mixed) | +0.58, +0.16, +0.02 (mean +0.25, consistent) |
| CB-BADGE v3 (+ difficulty weights) − Class-Balanced BADGE | +0.88, +1.00, +0.19 (mean +0.69, consistent) | +0.14, +0.57, -0.65 (mean +0.02, mixed) | +1.48, +2.10, +1.16 (mean +1.58, consistent) |
| CB-BADGE v2 (post-batch target) − BADGE | -0.80, -0.63, -0.60 (mean -0.68, consistent) | +0.18, +0.39, +0.56 (mean +0.38, consistent) | -0.22, +1.00, -0.28 (mean +0.17, mixed) |
| CB-BADGE v3 (+ difficulty weights) − BADGE | -0.63, +0.36, +0.11 (mean -0.05, mixed) | +0.07, +0.80, +0.02 (mean +0.30, consistent) | +0.68, +2.94, +0.86 (mean +1.49, consistent) |
| CB-BADGE v2 (post-batch target) − Random | -0.10, -0.05, -0.72 (mean -0.29, consistent) | +0.32, +0.22, +0.19 (mean +0.24, consistent) | +1.84, +0.94, +1.32 (mean +1.37, consistent) |
| CB-BADGE v3 (+ difficulty weights) − Random | +0.07, +0.94, -0.01 (mean +0.33, mixed) | +0.21, +0.63, -0.35 (mean +0.17, mixed) | +2.74, +2.88, +2.46 (mean +2.69, consistent) |

## Minority share of the labeled set (overshoot check, 0.5 = balanced)

| Method | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 |
|---|---|---|---|---|---|---|
| BADGE | 0.200 | 0.329 | 0.389 | 0.420 | 0.435 | 0.453 |
| Class-Balanced BADGE | 0.200 | 0.428 | 0.527 | 0.503 | 0.519 | 0.483 |
| CB-BADGE v2 (post-batch target) | 0.200 | 0.421 | 0.493 | 0.505 | 0.509 | 0.505 |
| CB-BADGE v3 (+ difficulty weights) | 0.200 | 0.422 | 0.501 | 0.515 | 0.513 | 0.520 |
