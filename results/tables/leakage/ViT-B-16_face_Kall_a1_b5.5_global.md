# Leakage check: ViT-B-16_face_Kall_a1_b5.5_global

Identity normalisation: global. K = all per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 1, beta = 5.5; probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.538 ± 0.000 | 0.563 ± 0.015 | +2.5 ± 1.5 | 100% | 748 |
| linear_probe | 0.504 ± 0.000 | 0.596 ± 0.017 | +9.1 ± 1.7 | 100% | 748 |
