# Evaluation: test_targeted

620 faces from 27 founders; class counts {'neutral': 398, 'happy': 81, 'surprised': 76, 'negative': 65}. 95% CIs: 2000 bootstrap samples of founders; for multi-seed runs the CI is for the seed-averaged macro-F1. Δ in F1 points.

| run | seeds | macro-F1 ± SD over seeds [95% CI] | accuracy | Δ vs zeroshot ViT-B-16 face K=0 [95% CI] |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 1 | 0.541 [0.471, 0.585] | 0.65 | -4.7 [-9.8, +1.6] |
| zeroshot ViT-B-16 face K=0 | 1 | 0.589 [0.479, 0.641] | 0.671 | — |
| emonet | 1 | 0.453 [0.379, 0.507] | 0.452 | -13.6 [-18.4, -7.4] |
| emonet_face+calib | 1 | 0.529 [0.425, 0.605] | 0.579 | -5.9 [-14.3, +2.4] |
| zeroshot_ViT-B-16+emonet_face+calib | 1 | 0.604 [0.498, 0.679] | 0.671 | +1.5 [-7.5, +9.8] |
| fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all | 1 | 0.651 [0.551, 0.710] | 0.716 | +6.2 [+1.4, +11.9] |

## Recall by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.75 | 0.46 | 0.51 | 0.42 |
| zeroshot ViT-B-16 face K=0 | 0.74 | 0.48 | 0.49 | 0.72 |
| emonet | 0.34 | 0.42 | 0.78 | 0.78 |
| emonet_face+calib | 0.56 | 0.47 | 0.78 | 0.6 |
| zeroshot_ViT-B-16+emonet_face+calib | 0.69 | 0.57 | 0.75 | 0.58 |
| fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all | 0.74 | 0.81 | 0.57 | 0.65 |

## Precision by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.76 | 0.84 | 0.39 | 0.34 |
| zeroshot ViT-B-16 face K=0 | 0.79 | 0.85 | 0.41 | 0.43 |
| emonet | 0.88 | 0.69 | 0.25 | 0.29 |
| emonet_face+calib | 0.83 | 0.63 | 0.32 | 0.38 |
| zeroshot_ViT-B-16+emonet_face+calib | 0.84 | 0.69 | 0.41 | 0.44 |
| fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all | 0.84 | 0.65 | 0.48 | 0.52 |
