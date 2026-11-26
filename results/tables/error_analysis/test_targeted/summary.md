# Error analysis: test_targeted

Macro-F1 (mean ± SD over seeds). `*` = fewer than 30 faces, too small to read.

| factor | level | n | zeroshot ViT-B-16 face K=0 | tip_adapter+founder ViT-B-16 face K=all | tip_adapter ViT-B-16 face K=all | emonet | fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all |
|---|---|---|---|---|---|---|---|
| all | all | 620 | 0.59 | 0.59 | 0.59 | 0.45 | 0.65 |
| talking | not talking | 268 | 0.60 | 0.59 | 0.60 | 0.52 | 0.64 |
| talking | talking | 352 | 0.55 | 0.55 | 0.55 | 0.34 | 0.62 |
| turned | facing camera | 481 | 0.59 | 0.59 | 0.59 | 0.48 | 0.66 |
| turned | turned | 139 | 0.52 | 0.52 | 0.52 | 0.34 | 0.59 |
| occluded | not occluded | 581 | 0.59 | 0.59 | 0.59 | 0.46 | 0.64 |
| occluded | occluded | 39 | 0.51 | 0.50 | 0.51 | 0.43 | 0.84 |
| sharpness | blurry | 184 | 0.58 | 0.59 | 0.58 | 0.38 | 0.70 |
| sharpness | medium | 216 | 0.59 | 0.59 | 0.59 | 0.49 | 0.63 |
| sharpness | sharp | 220 | 0.50 | 0.51 | 0.50 | 0.48 | 0.61 |
| face_size | small | 174 | 0.50 | 0.50 | 0.50 | 0.35 | 0.64 |
| face_size | medium | 211 | 0.65 | 0.65 | 0.65 | 0.47 | 0.64 |
| face_size | large | 235 | 0.56 | 0.56 | 0.56 | 0.52 | 0.65 |

## Recall by class

| class | zeroshot ViT-B-16 face K=0 | tip_adapter+founder ViT-B-16 face K=all | tip_adapter ViT-B-16 face K=all | emonet | fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all |
|---|---|---|---|---|---|
| neutral | 0.74 | 0.73 | 0.73 | 0.34 | 0.74 |
| happy | 0.48 | 0.48 | 0.48 | 0.42 | 0.81 |
| surprised | 0.49 | 0.49 | 0.49 | 0.78 | 0.57 |
| negative | 0.72 | 0.74 | 0.72 | 0.78 | 0.65 |
