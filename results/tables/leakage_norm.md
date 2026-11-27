# Does identity normalisation reduce leakage? (B2.7)

ViT-B/16 face features, 1,248 support + validation faces, person-disjoint vs random split, 10 seeds (test never used). Inflation = random-split − person-disjoint macro-F1, in F1 points, mean over seeds with a 95% t-interval. Δ = inflation minus the `none` inflation, paired by seed. Pre-registered: founder reduces inflation at a K if the Δ interval is below 0. Tip-Adapter's zero-shot part uses the frozen GATE prompts.

## Linear probe (primary)

| K | normalisation | person-disjoint | random split | inflation [95% CI] | Δ vs none [95% CI] |
|---|---|---|---|---|---|
| 16 | none | 0.375 | 0.416 | +4.1 [+0.8, +7.4] | — |
| 16 | founder | 0.411 | 0.392 | -1.8 [-6.3, +2.6] | -5.9 [-9.5, -2.4] |
| 16 | global | 0.370 | 0.419 | +4.9 [+1.7, +8.1] | +0.8 [-0.0, +1.6] |
| 16 | random | 0.342 | 0.388 | +4.6 [+0.7, +8.6] | +0.5 [-2.7, +3.7] |
| all | none | 0.506 | 0.595 | +8.9 [+7.8, +10.0] | — |
| all | founder | 0.512 | 0.538 | +2.7 [+1.2, +4.1] | -6.3 [-8.5, -4.0] |
| all | global | 0.504 | 0.596 | +9.1 [+7.9, +10.4] | +0.2 [-0.1, +0.6] |
| all | random | 0.489 | 0.569 | +8.0 [+7.0, +9.0] | -0.9 [-1.6, -0.3] |

## Tip-Adapter, α = 1, β = 5.5

| K | normalisation | person-disjoint | random split | inflation [95% CI] | Δ vs none [95% CI] |
|---|---|---|---|---|---|
| 16 | none | 0.520 | 0.520 | -0.1 [-2.9, +2.8] | — |
| 16 | founder | 0.553 | 0.548 | -0.5 [-1.7, +0.8] | -0.4 [-3.2, +2.3] |
| 16 | global | 0.552 | 0.555 | +0.4 [-0.9, +1.7] | +0.4 [-1.9, +2.8] |
| 16 | random | 0.560 | 0.554 | -0.6 [-1.8, +0.6] | -0.5 [-2.7, +1.6] |
| all | none | 0.337 | 0.402 | +6.5 [+4.6, +8.4] | — |
| all | founder | 0.530 | 0.549 | +1.9 [+0.8, +3.1] | -4.6 [-7.0, -2.1] |
| all | global | 0.538 | 0.563 | +2.5 [+1.4, +3.6] | -4.0 [-5.9, -2.1] |
| all | random | 0.564 | 0.516 | -4.8 [-6.4, -3.1] | -11.3 [-12.7, -9.8] |

## Tip-Adapter, GATE α / β

| K | normalisation | person-disjoint | random split | inflation [95% CI] | Δ vs none [95% CI] |
|---|---|---|---|---|---|
| 16 | none | 0.554 | 0.540 | -1.4 [-2.5, -0.3] | — |
| 16 | founder | 0.555 | 0.544 | -1.1 [-2.3, +0.1] | +0.3 [-0.2, +0.9] |
| all | none | 0.554 | 0.539 | -1.5 [-2.6, -0.4] | — |
| all | founder | 0.559 | 0.547 | -1.2 [-2.3, -0.2] | +0.3 [-0.2, +0.8] |
