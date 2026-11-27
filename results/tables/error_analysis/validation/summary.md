# Error analysis: validation

Macro-F1 (mean ± SD over seeds). `*` = fewer than 30 faces, too small to read.

| factor | level | n | zeroshot ViT-B/16 face | tip_adapter ViT-B/16 face K=16 | tip_adapter_idnorm ViT-B/16 face K=16 | emonet face |
|---|---|---|---|---|---|---|
| all | all | 500 | 0.42 | 0.55 ± 0.03 | 0.58 ± 0.03 | 0.46 |
| talking | not talking | 258 | 0.43 | 0.52 ± 0.03 | 0.57 ± 0.04 | 0.46 |
| talking | talking | 242 | 0.40 | 0.55 ± 0.05 | 0.57 ± 0.04 | 0.45 |
| turned | facing camera | 387 | 0.46 | 0.59 ± 0.03 | 0.62 ± 0.02 | 0.49 |
| turned | turned | 113 | 0.31 | 0.38 ± 0.02 | 0.41 ± 0.05 | 0.36 |
| occluded | not occluded | 458 | 0.44 | 0.57 ± 0.03 | 0.59 ± 0.03 | 0.47 |
| occluded | occluded | 42 | 0.21 | 0.32 ± 0.06 | 0.45 ± 0.07 | 0.30 |
| sharpness | blurry | 188 | 0.34 | 0.46 ± 0.03 | 0.48 ± 0.04 | 0.46 |
| sharpness | medium | 151 | 0.40 | 0.57 ± 0.03 | 0.63 ± 0.02 | 0.48 |
| sharpness | sharp | 161 | 0.53 | 0.61 ± 0.04 | 0.64 ± 0.05 | 0.44 |
| face_size | small | 171 | 0.37 | 0.49 ± 0.04 | 0.53 ± 0.04 | 0.49 |
| face_size | medium | 168 | 0.42 | 0.56 ± 0.05 | 0.59 ± 0.04 | 0.45 |
| face_size | large | 161 | 0.48 | 0.59 ± 0.03 | 0.63 ± 0.06 | 0.43 |

## Recall by class

| class | zeroshot ViT-B/16 face | tip_adapter ViT-B/16 face K=16 | tip_adapter_idnorm ViT-B/16 face K=16 | emonet face |
|---|---|---|---|---|
| neutral | 0.49 | 0.61 | 0.66 | 0.52 |
| happy | 0.43 | 0.62 | 0.62 | 0.58 |
| surprised | 0.5 | 0.62 | 0.65 | 0.46 |
| negative | 0.55 | 0.64 | 0.69 | 0.55 |
