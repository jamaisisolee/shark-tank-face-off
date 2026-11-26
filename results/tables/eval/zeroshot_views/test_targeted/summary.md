# Evaluation: test_targeted

620 faces from 27 founders; class counts {'neutral': 398, 'happy': 81, 'surprised': 76, 'negative': 65}. 95% CIs: 2000 bootstrap samples of founders; for multi-seed runs the CI is for the seed-averaged macro-F1.

| run | seeds | macro-F1 ± SD over seeds [95% CI] | accuracy |
|---|---|---|---|
| zeroshot RN50 face K=0 | 1 | 0.541 [0.471, 0.585] | 0.65 |
| zeroshot RN50 wide K=0 | 1 | 0.471 [0.403, 0.522] | 0.613 |
| zeroshot ViT-B-16 face K=0 | 1 | 0.589 [0.479, 0.641] | 0.671 |
| zeroshot ViT-B-16 wide K=0 | 1 | 0.555 [0.471, 0.600] | 0.687 |

## Recall by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.75 | 0.46 | 0.51 | 0.42 |
| zeroshot RN50 wide K=0 | 0.76 | 0.47 | 0.37 | 0.2 |
| zeroshot ViT-B-16 face K=0 | 0.74 | 0.48 | 0.49 | 0.72 |
| zeroshot ViT-B-16 wide K=0 | 0.84 | 0.47 | 0.29 | 0.49 |

## Precision by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.76 | 0.84 | 0.39 | 0.34 |
| zeroshot RN50 wide K=0 | 0.7 | 0.86 | 0.29 | 0.26 |
| zeroshot ViT-B-16 face K=0 | 0.79 | 0.85 | 0.41 | 0.43 |
| zeroshot ViT-B-16 wide K=0 | 0.73 | 0.88 | 0.39 | 0.49 |
