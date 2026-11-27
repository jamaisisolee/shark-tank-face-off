# Leakage check: ViT-B-16_face_Kall_a1_b5.5

Identity normalisation: none. K = all per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 1, beta = 5.5; probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.337 ± 0.000 | 0.402 ± 0.026 | +6.5 ± 2.6 | 100% | 748 |
| linear_probe | 0.506 ± 0.000 | 0.595 ± 0.016 | +8.9 ± 1.6 | 100% | 748 |
