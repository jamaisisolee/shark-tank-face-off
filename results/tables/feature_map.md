# Feature map (B2.6): numbers behind figures/feature_map

ViT-B-16 face, 748 labelled support faces, 45 founders; test never used. All in %, computed in the full 512-D space (nearest = nearest other support face by cosine); pc1/pc2 = share of variance kept by the 2D picture.

| features | n_faces | n_founders | nn_same_person | nn_same_expression | eta2_founder | eta2_expression | pc1_var | pc2_var |
|---|---|---|---|---|---|---|---|---|
| Raw CLIP features | 748 | 45 | 99.2 | 58.0 | 66.0 | 2.8 | 12.4 | 7.0 |
| Founder mean removed (GATE) | 748 | 45 | 51.2 | 58.2 | 7.6 | 2.7 | 9.9 | 8.5 |
| Identity directions removed (k = 44) | 748 | 45 | 41.0 | 57.9 | 7.4 | 2.3 | 8.3 | 6.3 |
