# Phase 4.2: memory vote options, validation

Zero-shot ViT-B-16 face: macro-F1 0.554 (500 faces, 18 founders). Settings selected on validation, so these numbers are optimistic; differences under ~0.02 are noise.

| features | K | vote | selected | macro-F1 (mean ± SD over draws) | Δ vs zero-shot (F1 pts) | % predictions changed | % fixed / % broken | grid edge |
|---|---|---|---|---|---|---|---|---|
| none | 1 | exp | α=0.01, β=1 | 0.554 ± 0.000 | 0.0 | 0.0 | 0.0 / 0.0 | beta=1 at low edge, alpha=0.01 at low edge |
| none | 1 | zsoftmax | α=1, τ=0.125, m=5 | 0.555 ± 0.005 | 0.1 | 2.6 | 1.0 / 1.0 | tau=0.125 at low edge |
| none | 4 | exp | α=0.01, β=12 | 0.554 ± 0.000 | 0.0 | 0.0 | 0.0 / 0.0 | alpha=0.01 at low edge |
| none | 4 | zsoftmax | α=0.0625, τ=0.125, m=20 | 0.554 ± 0.001 | -0.0 | 0.1 | 0.0 / 0.0 | tau=0.125 at low edge, alpha=0.0625 at low edge |
| none | 8 | exp | α=0.01, β=16 | 0.554 ± 0.000 | 0.0 | 0.0 | 0.0 / 0.0 | alpha=0.01 at low edge |
| none | 8 | zsoftmax | α=0.125, τ=0.125, m=1 | 0.556 ± 0.003 | 0.2 | 3.9 | 1.4 / 1.7 |  |
| none | 16 | exp | α=0.01, β=16 | 0.554 ± 0.000 | 0.0 | 0.0 | 0.0 / 0.0 | alpha=0.01 at low edge |
| none | 16 | zsoftmax | α=0.25, τ=1, m=5 | 0.559 ± 0.005 | 0.4 | 4.0 | 1.3 / 1.8 |  |
| none | 32 | exp | α=0.01, β=16 | 0.554 ± 0.000 | 0.0 | 0.0 | 0.0 / 0.0 | alpha=0.01 at low edge |
| none | 32 | zsoftmax | α=0.0625, τ=0.125, m=1 | 0.559 ± 0.006 | 0.5 | 2.3 | 0.9 / 1.0 | alpha=0.0625 at low edge |
| none | all | exp | α=0.01, β=24 | 0.554 ± 0.000 | 0.0 | 0.0 | 0.0 / 0.0 | alpha=0.01 at low edge |
| none | all | zsoftmax | α=1, τ=0.5, m=20 | 0.559 ± 0.000 | 0.5 | 10.2 | 2.6 / 5.0 |  |
| founder | 1 | exp | α=1, β=1 | 0.559 ± 0.009 | 0.5 | 3.5 | 1.4 / 1.4 | beta=1 at low edge |
| founder | 1 | zsoftmax | α=0.125, τ=0.125, m=1 | 0.561 ± 0.010 | 0.7 | 4.1 | 1.8 / 1.6 |  |
| founder | 4 | exp | α=5, β=5.5 | 0.557 ± 0.008 | 0.3 | 4.9 | 1.7 / 2.1 |  |
| founder | 4 | zsoftmax | α=0.125, τ=0.125, m=1 | 0.560 ± 0.008 | 0.6 | 4.7 | 1.9 / 1.8 |  |
| founder | 8 | exp | α=0.3, β=3 | 0.557 ± 0.004 | 0.3 | 2.8 | 1.0 / 1.2 |  |
| founder | 8 | zsoftmax | α=0.5, τ=1, m=all | 0.559 ± 0.008 | 0.5 | 4.6 | 1.7 / 1.9 |  |
| founder | 16 | exp | α=0.1, β=3 | 0.555 ± 0.004 | 0.0 | 1.8 | 0.6 / 1.0 |  |
| founder | 16 | zsoftmax | α=0.0625, τ=0.125, m=1 | 0.560 ± 0.005 | 0.5 | 2.9 | 1.3 / 1.2 | alpha=0.0625 at low edge |
| founder | 32 | exp | α=0.3, β=5.5 | 0.556 ± 0.002 | 0.1 | 2.4 | 0.8 / 1.3 |  |
| founder | 32 | zsoftmax | α=0.0625, τ=0.125, m=1 | 0.561 ± 0.004 | 0.7 | 2.8 | 1.3 / 1.1 | alpha=0.0625 at low edge |
| founder | all | exp | α=3, β=12 | 0.559 ± 0.000 | 0.5 | 2.0 | 0.8 / 0.8 |  |
| founder | all | zsoftmax | α=0.5, τ=0.25, m=20 | 0.564 ± 0.000 | 0.9 | 7.0 | 2.6 / 3.2 |  |
