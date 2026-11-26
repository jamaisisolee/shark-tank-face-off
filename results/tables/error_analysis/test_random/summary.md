# Error analysis: test_random

Macro-F1 (mean ± SD over seeds). `*` = fewer than 30 faces, too small to read.

| factor | level | n | zeroshot ViT-B-16 face K=0 | tip_adapter+founder ViT-B-16 face K=all | tip_adapter ViT-B-16 face K=all | emonet | fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all |
|---|---|---|---|---|---|---|---|
| all | all | 186 | 0.56 | 0.56 | 0.56 | 0.51 | 0.60 |
| talking | not talking | 102 | 0.54 | 0.54 | 0.54 | 0.64 | 0.62 |
| talking | talking | 84 | 0.54 | 0.54 | 0.54 | 0.32 | 0.50 |
| turned | facing camera | 148 | 0.56 | 0.56 | 0.56 | 0.54 | 0.61 |
| turned | turned | 38 | 0.59 | 0.59 | 0.59 | 0.39 | 0.50 |
| occluded | not occluded | 172 | 0.52 | 0.52 | 0.52 | 0.51 | 0.61 |
| occluded | occluded | 14 | 0.76 * | 0.76 * | 0.76 * | 0.59 * | 0.46 * |
| sharpness | blurry | 66 | 0.54 | 0.54 | 0.54 | 0.54 | 0.56 |
| sharpness | medium | 57 | 0.46 | 0.46 | 0.46 | 0.47 | 0.52 |
| sharpness | sharp | 63 | 0.65 | 0.65 | 0.65 | 0.53 | 0.75 |
| face_size | small | 56 | 0.57 | 0.57 | 0.57 | 0.48 | 0.48 |
| face_size | medium | 67 | 0.55 | 0.55 | 0.55 | 0.54 | 0.62 |
| face_size | large | 63 | 0.54 | 0.54 | 0.54 | 0.48 | 0.61 |

## Recall by class

| class | zeroshot ViT-B-16 face K=0 | tip_adapter+founder ViT-B-16 face K=all | tip_adapter ViT-B-16 face K=all | emonet | fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all |
|---|---|---|---|---|---|
| neutral | 0.75 | 0.75 | 0.75 | 0.44 | 0.72 |
| happy | 0.55 | 0.55 | 0.55 | 0.7 | 0.82 |
| surprised | 0.5 | 0.5 | 0.5 | 0.57 | 0.43 |
| negative | 0.58 | 0.58 | 0.58 | 0.75 | 0.42 |
