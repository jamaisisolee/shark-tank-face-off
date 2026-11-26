# Identity diagnostic (B2.5): what the memory sees

ViT-B-16 face features. 748 support + 500 validation faces (63 founders); the test set is not used. Descriptive only: nothing is selected here. Feature versions with several seeds are averaged.

## 1. Average cosine between two labelled faces

| features | same founder, same expr. | same founder, diff. expr. | diff. founder, same expr. | diff. founder, diff. expr. |
|---|---|---|---|---|
| raw | 0.886 | 0.880 | 0.682 | 0.683 |
| founder mean (GATE) | 0.055 | 0.005 | 0.023 | 0.002 |
| global mean (control) | 0.654 | 0.628 | 0.003 | -0.009 |
| random founder (control) (10 seeds) | 0.781 | 0.766 | -0.002 | -0.009 |
| identity directions (ours) (k=4) | 0.885 | 0.880 | 0.738 | 0.739 |
| PCA directions (control) (k=4) | 0.896 | 0.890 | 0.741 | 0.742 |
| random directions (control) (k=4) | 0.886 | 0.880 | 0.683 | 0.683 |
| identity directions (ours) (k=8, re-centred) | 0.536 | 0.505 | 0.013 | -0.000 |
| PCA directions (control) (k=8, re-centred) | 0.585 | 0.545 | 0.011 | -0.001 |
| random directions (control) (k=8, re-centred) | 0.656 | 0.631 | 0.006 | -0.005 |
| identity directions (ours) (k=44) | 0.898 | 0.895 | 0.858 | 0.858 |
| PCA directions (control) (k=44) | 0.921 | 0.919 | 0.871 | 0.871 |
| random directions (control) (k=44) | 0.886 | 0.880 | 0.683 | 0.683 |

## 2-3. Nearest neighbours

NN = a support face's nearest other support face. Vote = each validation face's nearest support face (no shared founders, as in the real memory). Always guessing neutral: accuracy 62.0%, macro-F1 0.191.

| features | NN same person % | NN same expression % | NN same shot % | vote accuracy % | vote macro-F1 |
|---|---|---|---|---|---|
| raw | 99.2 | 58.0 | 0.0 | 44.2 | 0.300 |
| founder mean (GATE) | 51.2 | 58.2 | 0.0 | 57.0 | 0.400 |
| global mean (control) | 99.3 | 59.6 | 0.0 | 49.4 | 0.356 |
| random founder (control) (10 seeds) | 100.0 | 59.3 | 0.0 | 46.5 | 0.318 |
| identity directions (ours) (k=4) | 98.7 | 59.0 | 0.0 | 48.8 | 0.323 |
| PCA directions (control) (k=4) | 99.3 | 58.4 | 0.0 | 49.8 | 0.348 |
| random directions (control) (k=4) | 99.2 | 57.9 | 0.0 | 44.1 | 0.301 |
| identity directions (ours) (k=8, re-centred) | 97.2 | 60.4 | 0.0 | 55.2 | 0.410 |
| PCA directions (control) (k=8, re-centred) | 98.7 | 60.0 | 0.0 | 54.2 | 0.409 |
| random directions (control) (k=8, re-centred) | 99.4 | 59.8 | 0.0 | 49.5 | 0.354 |
| identity directions (ours) (k=44) | 41.0 | 57.9 | 0.0 | 58.6 | 0.442 |
| PCA directions (control) (k=44) | 75.0 | 53.6 | 0.0 | 45.4 | 0.296 |
| random directions (control) (k=44) | 99.3 | 58.0 | 0.0 | 44.8 | 0.307 |

## 4. Share of feature variance explained (η², with permutation baseline)

η² = between-group / total sum of squares over all feature dimensions. 'Chance' = mean η² with the labels shuffled (200 times): with 63 founders, grouping alone explains some variance.

| features | founder | expression | expression within founder |
|---|---|---|---|
| raw | 64.9% (chance 5.0%) | 2.0% (chance 0.2%) | 2.0% (chance 0.2%) |
| founder mean (GATE) | 6.8% (chance 5.0%) | 2.4% (chance 0.2%) | 2.2% (chance 0.2%) |
| global mean (control) | 65.5% (chance 5.0%) | 2.1% (chance 0.2%) | 2.1% (chance 0.2%) |
| random founder (control) (10 seeds) | 78.4% (chance 5.0%) | 1.7% (chance 0.2%) | 2.0% (chance 0.2%) |
| identity directions (ours) (k=4) | 57.0% (chance 5.0%) | 2.0% (chance 0.2%) | 2.0% (chance 0.2%) |
| PCA directions (control) (k=4) | 60.6% (chance 5.0%) | 2.0% (chance 0.2%) | 2.1% (chance 0.2%) |
| random directions (control) (k=4) | 64.9% (chance 5.0%) | 2.0% (chance 0.2%) | 2.0% (chance 0.2%) |
| identity directions (ours) (k=8, re-centred) | 52.6% (chance 5.0%) | 2.3% (chance 0.2%) | 2.1% (chance 0.2%) |
| PCA directions (control) (k=8, re-centred) | 57.2% (chance 5.0%) | 2.2% (chance 0.2%) | 2.3% (chance 0.2%) |
| random directions (control) (k=8, re-centred) | 65.4% (chance 5.0%) | 2.1% (chance 0.2%) | 2.1% (chance 0.2%) |
| identity directions (ours) (k=44) | 30.3% (chance 5.0%) | 2.2% (chance 0.2%) | 1.9% (chance 0.2%) |
| PCA directions (control) (k=44) | 41.4% (chance 5.0%) | 1.1% (chance 0.2%) | 0.7% (chance 0.2%) |
| random directions (control) (k=44) | 64.9% (chance 5.0%) | 2.0% (chance 0.2%) | 2.0% (chance 0.2%) |
