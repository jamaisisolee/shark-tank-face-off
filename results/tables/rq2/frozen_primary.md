# RQ2: frozen_primary

Exploratory (n = 56 pitches); no causal claims.

Window: presentation + qa. Data: 8568 faces, 3776 shots, 90 of 90 founders with ≥ 10 shots, 56 pitches. Season-aware CV (5 folds), L2 logistic regression (C = 1); CIs from 2000 pitch bootstrap samples.

| outcome | model | ROC-AUC [95% CI] | ΔAUC vs previous [95% CI] | PR-AUC [95% CI] | prevalence | Brier [95% CI] |
|---|---|---|---|---|---|---|
| Got deal | M0 business | 0.48 [0.33, 0.64] | — | 0.58 [0.40, 0.75] | 0.52 | 0.28 [0.23, 0.32] |
| Got deal | M1 + smile | 0.48 [0.32, 0.64] | -0.01 [-0.05, +0.03] | 0.55 [0.38, 0.74] | 0.52 | 0.28 [0.24, 0.32] |
| Got deal | M2 + expressions | 0.55 [0.39, 0.70] | +0.07 [-0.06, +0.20] | 0.61 [0.44, 0.78] | 0.52 | 0.27 [0.22, 0.32] |
| ≥ 1 offer | M0 business | 0.51 [0.35, 0.67] | — | 0.64 [0.47, 0.81] | 0.61 | 0.26 [0.21, 0.31] |
| ≥ 1 offer | M1 + smile | 0.48 [0.32, 0.65] | -0.03 [-0.09, +0.03] | 0.61 [0.46, 0.78] | 0.61 | 0.27 [0.22, 0.32] |
| ≥ 1 offer | M2 + expressions | 0.57 [0.40, 0.73] | +0.09 [-0.06, +0.22] | 0.67 [0.51, 0.83] | 0.61 | 0.25 [0.20, 0.31] |
