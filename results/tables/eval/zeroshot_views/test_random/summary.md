# Evaluation: test_random

186 faces from 27 founders; class counts {'neutral': 87, 'happy': 73, 'surprised': 14, 'negative': 12}. 95% CIs: 2000 bootstrap samples of founders; for multi-seed runs the CI is for the seed-averaged macro-F1.

| run | seeds | macro-F1 ± SD over seeds [95% CI] | accuracy |
|---|---|---|---|
| zeroshot RN50 face K=0 | 1 | 0.501 [0.421, 0.571] | 0.624 |
| zeroshot RN50 wide K=0 | 1 | 0.431 [0.357, 0.497] | 0.608 |
| zeroshot ViT-B-16 face K=0 | 1 | 0.562 [0.450, 0.642] | 0.64 |
| zeroshot ViT-B-16 wide K=0 | 1 | 0.436 [0.348, 0.511] | 0.591 |

## Recall by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.82 | 0.48 | 0.5 | 0.25 |
| zeroshot RN50 wide K=0 | 0.84 | 0.47 | 0.36 | 0.08 |
| zeroshot ViT-B-16 face K=0 | 0.75 | 0.55 | 0.5 | 0.58 |
| zeroshot ViT-B-16 wide K=0 | 0.79 | 0.48 | 0.29 | 0.17 |

## Precision by class

| run | neutral | happy | surprised | negative |
|---|---|---|---|---|
| zeroshot RN50 face K=0 | 0.61 | 1.0 | 0.41 | 0.18 |
| zeroshot RN50 wide K=0 | 0.6 | 0.97 | 0.26 | 0.1 |
| zeroshot ViT-B-16 face K=0 | 0.62 | 0.89 | 0.44 | 0.33 |
| zeroshot ViT-B-16 wide K=0 | 0.57 | 0.95 | 0.29 | 0.15 |
