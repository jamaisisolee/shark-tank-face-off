# Leakage check: ViT-B-16_face_K16_gate_founder

Identity normalisation: founder. K = 16 per class (max 2 per founder per class unless K = all), Tip-Adapter alpha = 0.1, beta = 3 (GATE selection); probe lam = 0.1; 10 seeds, ViT-B-16 face features. Evaluated on the 500 validation-sized set; test faces are never used.

| method | person-disjoint F1 | random split F1 | inflation (F1 points) | eval faces whose founder is in cache (random) | cache size |
|---|---|---|---|---|---|
| tip_adapter | 0.555 ± 0.005 | 0.544 ± 0.016 | -1.1 ± 1.7 | 67% | 64 |
