# Is the model as good as a second human? (B2.9)

Round 1 faces labelled independently by two annotators (Jan, Cecilia), four classes. Faces where either said 'uncertain' are dropped. Existing frozen predictions only; nothing is fitted or selected. CIs: 95% founder bootstrap (2,000 resamples).

## Random test: 163 faces, 27 founders (23 of 186 dropped as uncertain)

### Fair yardstick: agreement with ONE annotator

| rater | κ with one human [95% CI] | % same label | κ vs Jan / vs Cecilia | Δκ vs human-human [95% CI] |
|---|---|---|---|---|
| Human vs human (Jan vs Cecilia) | 0.53 [0.44, 0.62] | 72% |  |  |
| Zero-shot CLIP vs a human (mean of Jan, Cecilia) | 0.36 [0.24, 0.47] | 61% | 0.36 / 0.35 | -0.17 [-0.29, -0.06] |
| EmoNet vs a human (mean of Jan, Cecilia) | 0.39 [0.30, 0.48] | 56% | 0.34 / 0.44 | -0.14 [-0.26, -0.02] |
| Combined model vs a human (mean of Jan, Cecilia) | 0.58 [0.49, 0.66] | 75% | 0.59 / 0.56 | +0.05 [-0.05, +0.15] |

### Against the adjudicated label (inflated for the humans: they agreed it)

| rater | κ | macro-F1 | accuracy |
|---|---|---|---|
| Jan | 0.68 | 0.48 | 82% |
| Cecilia | 0.82 | 0.82 | 88% |
| Zero-shot CLIP | 0.40 | 0.54 | 63% |
| EmoNet | 0.42 | 0.52 | 58% |
| Combined model | 0.61 | 0.64 | 76% |

### Faces the humans agreed on vs disagreed on (model accuracy vs adjudicated label)

| model | agreed: n, accuracy | disagreed: n, accuracy | disagreed: sides with a human |
|---|---|---|---|
| Zero-shot CLIP | 117, 66% | 46, 57% | 96% |
| EmoNet | 117, 64% | 46, 43% | 72% |
| Combined model | 117, 85% | 46, 52% | 93% |

### How often each rater uses each class

| rater | neutral | happy | surprised | negative |
|---|---|---|---|---|
| Jan | 58% | 42% | 0% | 1% |
| Cecilia | 37% | 45% | 9% | 9% |
| Adjudicated | 47% | 41% | 6% | 6% |
| Zero-shot CLIP | 59% | 24% | 7% | 10% |
| EmoNet | 26% | 33% | 28% | 14% |
| Combined model | 44% | 42% | 8% | 6% |

## Validation: 111 faces, 18 founders (11 of 122 dropped as uncertain)

### Fair yardstick: agreement with ONE annotator

| rater | κ with one human [95% CI] | % same label | κ vs Jan / vs Cecilia | Δκ vs human-human [95% CI] |
|---|---|---|---|---|
| Human vs human (Jan vs Cecilia) | 0.48 [0.34, 0.62] | 69% |  |  |
| Zero-shot CLIP vs a human (mean of Jan, Cecilia) | 0.29 [0.16, 0.41] | 56% | 0.29 / 0.29 | -0.19 [-0.33, -0.05] |
| EmoNet vs a human (mean of Jan, Cecilia) | 0.38 [0.29, 0.46] | 57% | 0.31 / 0.44 | -0.10 [-0.24, +0.03] |
| Combined model vs a human (mean of Jan, Cecilia) | 0.53 [0.42, 0.64] | 71% | 0.50 / 0.57 | +0.06 [-0.03, +0.13] |

### Against the adjudicated label (inflated for the humans: they agreed it)

| rater | κ | macro-F1 | accuracy |
|---|---|---|---|
| Jan | 0.56 | 0.53 | 76% |
| Cecilia | 0.81 | 0.77 | 88% |
| Zero-shot CLIP | 0.32 | 0.45 | 57% |
| EmoNet | 0.38 | 0.47 | 57% |
| Combined model | 0.50 | 0.51 | 68% |

### Faces the humans agreed on vs disagreed on (model accuracy vs adjudicated label)

| model | agreed: n, accuracy | disagreed: n, accuracy | disagreed: sides with a human |
|---|---|---|---|
| Zero-shot CLIP | 77, 66% | 34, 35% | 65% |
| EmoNet | 77, 66% | 34, 35% | 71% |
| Combined model | 77, 86% | 34, 29% | 76% |

### How often each rater uses each class

| rater | neutral | happy | surprised | negative |
|---|---|---|---|---|
| Jan | 66% | 29% | 5% | 1% |
| Cecilia | 49% | 32% | 10% | 10% |
| Adjudicated | 54% | 30% | 6% | 10% |
| Zero-shot CLIP | 56% | 14% | 15% | 15% |
| EmoNet | 36% | 24% | 23% | 16% |
| Combined model | 47% | 33% | 12% | 8% |
