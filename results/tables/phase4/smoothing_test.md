# Phase 4.3: smoothing, test (post-GATE, run once)

Settings frozen from validation (data/predictions/phase4/smoothing_selected.json). Founder-bootstrap CIs and paired Δ from evaluate.py:

| split | run | macro-F1 [95% CI] | Δ vs no smoothing [95% CI] |
|---|---|---|---|
| test_random | smoothing:zeroshot face | 0.562 [0.450, 0.642] | — |
| test_random | smoothing:zeroshot+shot-w2 face | 0.574 [0.468, 0.651] | +1.2 [-1.9, +4.0] |
| test_targeted | smoothing:zeroshot face | 0.589 [0.479, 0.641] | — |
| test_targeted | smoothing:zeroshot+shot-w2 face | 0.592 [0.471, 0.651] | +0.3 [-3.0, +2.9] |
| test_random | smoothing:probe+zs+founder face | 0.615 [0.493, 0.704] | — |
| test_random | smoothing:probe+zs+founder+1-w2 face | 0.576 [0.481, 0.656] | -3.9 [-9.2, +1.7] |
| test_targeted | smoothing:probe+zs+founder face | 0.630 [0.522, 0.682] | — |
| test_targeted | smoothing:probe+zs+founder+1-w2 face | 0.634 [0.529, 0.682] | +0.5 [-2.1, +3.5] |
| test_random | smoothing:combined face | 0.597 [0.494, 0.672] | — |
| test_random | smoothing:combined+1-w4 face | 0.572 [0.456, 0.667] | -2.6 [-8.8, +1.6] |
| test_targeted | smoothing:combined face | 0.651 [0.551, 0.710] | — |
| test_targeted | smoothing:combined+1-w4 face | 0.653 [0.550, 0.711] | +0.2 [-1.5, +1.5] |

| split | model | window | w_self | macro_F1 | F1_talking | F1_not_talking | % with ≥1 neighbour | % changed | % fixed | % broken |
|---|---|---|---|---|---|---|---|---|---|---|
| test_random | zeroshot | none | 0 | 0.562 | 0.536 | 0.545 |  | 0.0 | 0.0 | 0.0 |
| test_random | zeroshot | shot | 2 | 0.574 | 0.567 | 0.545 | 70.4 | 6.5 | 3.8 | 2.7 |
| test_random | probe+zs+founder | none | 0 | 0.615 | 0.528 | 0.636 |  | 0.0 | 0.0 | 0.0 |
| test_random | probe+zs+founder | 1 | 2 | 0.576 | 0.434 | 0.62 | 74.7 | 7.5 | 3.2 | 4.3 |
| test_random | combined | none | 0 | 0.597 | 0.497 | 0.617 |  | 0.0 | 0.0 | 0.0 |
| test_random | combined | 1 | 4 | 0.572 | 0.5 | 0.582 | 74.7 | 3.2 | 1.6 | 1.6 |
| test_targeted | zeroshot | none | 0 | 0.589 | 0.551 | 0.603 |  | 0.0 | 0.0 | 0.0 |
| test_targeted | zeroshot | shot | 2 | 0.592 | 0.519 | 0.623 | 79.0 | 11.1 | 5.8 | 3.7 |
| test_targeted | probe+zs+founder | none | 0 | 0.63 | 0.577 | 0.615 |  | 0.0 | 0.0 | 0.0 |
| test_targeted | probe+zs+founder | 1 | 2 | 0.634 | 0.561 | 0.641 | 81.1 | 8.2 | 4.2 | 2.7 |
| test_targeted | combined | none | 0 | 0.651 | 0.616 | 0.636 |  | 0.0 | 0.0 | 0.0 |
| test_targeted | combined | 1 | 4 | 0.653 | 0.608 | 0.646 | 81.1 | 5.5 | 2.6 | 1.9 |
