# Leakage check: ViT-B-16_face_Kall_a1_b5.5_founder

Identity normalisation: founder. K = all per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 1, beta = 5.5; probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.530 ± 0.000 | 0.549 ± 0.016 | +1.9 ± 1.6 | 100% | 748 |
| linear_probe | 0.512 ± 0.000 | 0.538 ± 0.021 | +2.7 ± 2.1 | 100% | 748 |
