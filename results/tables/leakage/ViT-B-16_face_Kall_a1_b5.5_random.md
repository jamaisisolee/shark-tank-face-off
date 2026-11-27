# Leakage check: ViT-B-16_face_Kall_a1_b5.5_random

Identity normalisation: random. K = all per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 1, beta = 5.5; probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.564 ± 0.000 | 0.516 ± 0.023 | -4.8 ± 2.3 | 100% | 748 |
| linear_probe | 0.489 ± 0.000 | 0.569 ± 0.014 | +8.0 ± 1.4 | 100% | 748 |
