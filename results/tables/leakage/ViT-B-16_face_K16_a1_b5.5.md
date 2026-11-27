# Leakage check: ViT-B-16_face_K16_a1_b5.5

Identity normalisation: none. K = 16 per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 1, beta = 5.5; probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.520 ± 0.017 | 0.520 ± 0.026 | -0.1 ± 3.9 | 67% | 64 |
| linear_probe | 0.375 ± 0.036 | 0.416 ± 0.031 | +4.1 ± 4.6 | 67% | 64 |
