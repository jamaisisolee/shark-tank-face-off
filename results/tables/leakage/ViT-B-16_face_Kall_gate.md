# Leakage check: ViT-B-16_face_Kall_gate

Identity normalisation: none. K = all per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 0.01, beta = 24 (GATE selection); probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.554 ± 0.000 | 0.539 ± 0.016 | -1.5 ± 1.6 | 100% | 748 |
