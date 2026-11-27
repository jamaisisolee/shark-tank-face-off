# Leakage check: ViT-B-16_face_K16_a1_b5.5_global

Identity normalisation: global. K = 16 per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 1, beta = 5.5; probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.552 ± 0.003 | 0.555 ± 0.020 | +0.4 ± 1.8 | 67% | 64 |
| linear_probe | 0.370 ± 0.036 | 0.419 ± 0.031 | +4.9 ± 4.5 | 67% | 64 |
