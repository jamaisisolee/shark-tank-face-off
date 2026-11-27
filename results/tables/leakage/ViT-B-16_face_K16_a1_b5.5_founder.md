# Leakage check: ViT-B-16_face_K16_a1_b5.5_founder

Identity normalisation: founder. K = 16 per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 1, beta = 5.5; probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.553 ± 0.004 | 0.548 ± 0.017 | -0.5 ± 1.7 | 67% | 64 |
| linear_probe | 0.411 ± 0.042 | 0.392 ± 0.035 | -1.8 ± 6.2 | 67% | 64 |
