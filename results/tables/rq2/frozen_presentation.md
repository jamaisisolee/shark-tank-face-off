# RQ2: frozen_presentation

Exploratory (n = 56 pitches); no causal claims.

Window: presentation. Data: 3365 faces, 1363 shots, 79 of 90 founders with ≥ 10 shots, 53 pitches. Season-aware CV (5 folds), L2 logistic regression (C = 1); CIs from 2000 pitch bootstrap samples.

| outcome | model | ROC-AUC [95% CI] | ΔAUC vs previous [95% CI] | PR-AUC [95% CI] | prevalence | Brier [95% CI] |
|---|---|---|---|---|---|---|
| Got deal | M0 business | 0.54 [0.38, 0.71] | — | 0.59 [0.41, 0.78] | 0.51 | 0.27 [0.23, 0.32] |
| Got deal | M1 + smile | 0.52 [0.36, 0.68] | -0.03 [-0.10, +0.04] | 0.60 [0.41, 0.78] | 0.51 | 0.28 [0.23, 0.33] |
| Got deal | M2 + expressions | 0.54 [0.39, 0.70] | +0.03 [-0.10, +0.16] | 0.61 [0.42, 0.79] | 0.51 | 0.27 [0.22, 0.33] |
| ≥ 1 offer | M0 business | 0.52 [0.35, 0.67] | — | 0.63 [0.45, 0.81] | 0.58 | 0.27 [0.22, 0.31] |
| ≥ 1 offer | M1 + smile | 0.52 [0.36, 0.68] | +0.01 [-0.10, +0.10] | 0.65 [0.47, 0.81] | 0.58 | 0.27 [0.22, 0.32] |
| ≥ 1 offer | M2 + expressions | 0.53 [0.37, 0.69] | +0.00 [-0.11, +0.11] | 0.65 [0.48, 0.81] | 0.58 | 0.27 [0.21, 0.32] |
