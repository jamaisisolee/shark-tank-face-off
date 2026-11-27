# Evaluation: test_random

186 faces from 27 founders; class counts {'neutral': 87, 'happy': 73, 'surprised': 14, 'negative': 12}. 95% CIs: 2000 bootstrap samples of founders; for multi-seed runs the CI is for the seed-averaged macro-F1. Δ in F1 points.

| run | seeds | macro-F1 ± SD over seeds [95% CI] | accuracy | Δ vs zeroshot ViT-B-16 face K=0 [95% CI] |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 1 | 0.501 [0.421, 0.571] | 0.624 | -6.2 [-14.9, +4.4] |
| zeroshot ViT-B-16 face K=0 | 1 | 0.562 [0.450, 0.642] | 0.64 | — |
| emonet | 1 | 0.509 [0.426, 0.568] | 0.57 | -5.4 [-16.4, +6.1] |
| emonet_face+calib | 1 | 0.558 [0.477, 0.613] | 0.645 | -0.4 [-9.8, +9.6] |
| zeroshot_ViT-B-16+emonet_face+calib | 1 | 0.586 [0.473, 0.662] | 0.699 | +2.3 [-7.5, +12.2] |
| fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all | 1 | 0.597 [0.494, 0.672] | 0.72 | +3.5 [-5.6, +13.2] |

## Recall by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.82 | 0.48 | 0.5 | 0.25 |
| zeroshot ViT-B-16 face K=0 | 0.75 | 0.55 | 0.5 | 0.58 |
| emonet | 0.44 | 0.7 | 0.57 | 0.75 |
| emonet_face+calib | 0.63 | 0.71 | 0.5 | 0.5 |
| zeroshot_ViT-B-16+emonet_face+calib | 0.77 | 0.71 | 0.43 | 0.42 |
| fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all | 0.72 | 0.82 | 0.43 | 0.42 |

## Precision by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.61 | 1.0 | 0.41 | 0.18 |
| zeroshot ViT-B-16 face K=0 | 0.62 | 0.89 | 0.44 | 0.33 |
| emonet | 0.73 | 0.89 | 0.16 | 0.32 |
| emonet_face+calib | 0.65 | 0.9 | 0.23 | 0.46 |
| zeroshot_ViT-B-16+emonet_face+calib | 0.66 | 0.91 | 0.33 | 0.5 |
| fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all | 0.73 | 0.81 | 0.43 | 0.42 |
