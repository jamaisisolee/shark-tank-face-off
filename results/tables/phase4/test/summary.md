# Phase 4 test results (post-GATE, single run)

Settings frozen on validation and pushed before this run (commit f0b5025). Macro-F1 with founder-bootstrap 95% CI; Δ vs the raw run at the same K (paired). Random test: 186 faces / 27 founders; targeted: 620 faces.

Integrity: 48 of 48 raw/founder runs reproduce the published GATE test tables exactly.

## probe (ours = subspace-k44)

| K | split | raw | founder | ours | Δ ours vs raw [95% CI] | PCA | random dir. |
|---|---|---|---|---|---|---|---|
| 1 | test_random | 0.204 | 0.256 | 0.213 | +1.0 [-1.5, +3.8] | 0.186 | 0.206 |
| 1 | test_targeted | 0.225 | 0.251 | 0.227 | +0.2 [-2.0, +2.9] | 0.185 | 0.226 |
| 4 | test_random | 0.297 | 0.322 | 0.305 | +0.8 [-2.0, +4.2] | 0.235 | 0.291 |
| 4 | test_targeted | 0.301 | 0.351 | 0.322 | +2.1 [-0.5, +4.5] | 0.248 | 0.299 |
| 8 | test_random | 0.334 | 0.366 | 0.349 | +1.5 [-2.0, +4.9] | 0.242 | 0.337 |
| 8 | test_targeted | 0.343 | 0.392 | 0.350 | +0.7 [-2.5, +4.2] | 0.262 | 0.344 |
| 16 | test_random | 0.397 | 0.436 | 0.359 | -3.8 [-6.6, -0.8] | 0.257 | 0.393 |
| 16 | test_targeted | 0.377 | 0.442 | 0.365 | -1.3 [-4.5, +1.5] | 0.265 | 0.375 |
| 32 | test_random | 0.424 | 0.475 | 0.414 | -1.0 [-4.6, +2.9] | 0.293 | 0.422 |
| 32 | test_targeted | 0.435 | 0.492 | 0.415 | -2.0 [-5.2, +0.8] | 0.311 | 0.432 |
| all | test_random | 0.580 | 0.496 | 0.379 | -20.1 [-29.9, -9.8] | 0.302 | 0.505 |
| all | test_targeted | 0.531 | 0.561 | 0.410 | -12.1 [-17.8, -6.3] | 0.293 | 0.487 |

## probe+zeroshot (ours = subspace-k8rc)

| K | split | raw | founder | ours | Δ ours vs raw [95% CI] | PCA | random dir. |
|---|---|---|---|---|---|---|---|
| 1 | test_random | 0.568 | 0.570 | 0.559 | -0.9 [-1.9, -0.0] | 0.562 | 0.569 |
| 1 | test_targeted | 0.582 | 0.587 | 0.583 | +0.1 [-0.4, +0.5] | 0.582 | 0.582 |
| 4 | test_random | 0.566 | 0.571 | 0.566 | +0.0 [-0.7, +0.6] | 0.569 | 0.569 |
| 4 | test_targeted | 0.582 | 0.587 | 0.585 | +0.3 [-0.3, +0.7] | 0.591 | 0.583 |
| 8 | test_random | 0.571 | 0.570 | 0.574 | +0.3 [-0.5, +1.1] | 0.572 | 0.570 |
| 8 | test_targeted | 0.587 | 0.590 | 0.590 | +0.3 [-0.1, +0.6] | 0.594 | 0.587 |
| 16 | test_random | 0.572 | 0.575 | 0.575 | +0.3 [-0.4, +1.0] | 0.582 | 0.570 |
| 16 | test_targeted | 0.588 | 0.588 | 0.588 | +0.0 [-0.4, +0.3] | 0.592 | 0.587 |
| 32 | test_random | 0.574 | 0.575 | 0.569 | -0.5 [-3.0, +2.4] | 0.584 | 0.570 |
| 32 | test_targeted | 0.586 | 0.587 | 0.583 | -0.3 [-1.4, +0.9] | 0.585 | 0.585 |
| all | test_random | 0.605 | 0.615 | 0.585 | -2.0 [-7.3, +2.6] | 0.590 | 0.603 |
| all | test_targeted | 0.605 | 0.630 | 0.586 | -1.9 [-6.1, +2.1] | 0.592 | 0.604 |

## tip_adapter (ours = subspace-k8rc, vote zsoftmax)

| K | split | raw | founder | ours | Δ ours vs raw [95% CI] | PCA | random dir. | % changed vs zero-shot (ours) |
|---|---|---|---|---|---|---|---|---|
| 1 | test_random | 0.570 | 0.559 | 0.556 | -1.3 [-3.1, +0.4] | 0.562 | 0.569 | 3.9 |
| 1 | test_targeted | 0.584 | 0.594 | 0.590 | +0.7 [-0.0, +1.3] | 0.591 | 0.586 | 3.1 |
| 4 | test_random | 0.562 | 0.555 | 0.562 | +0.0 [-1.3, +1.4] | 0.567 | 0.567 | 3.4 |
| 4 | test_targeted | 0.588 | 0.588 | 0.586 | -0.3 [-1.1, +0.7] | 0.590 | 0.587 | 3.1 |
| 8 | test_random | 0.565 | 0.566 | 0.568 | +0.3 [-0.5, +1.1] | 0.570 | 0.575 | 3.4 |
| 8 | test_targeted | 0.590 | 0.587 | 0.591 | +0.1 [-0.5, +0.8] | 0.594 | 0.593 | 3.3 |
| 16 | test_random | 0.567 | 0.574 | 0.569 | +0.2 [-0.7, +1.3] | 0.568 | 0.575 | 4.5 |
| 16 | test_targeted | 0.586 | 0.588 | 0.588 | +0.2 [-0.5, +1.0] | 0.593 | 0.586 | 5.3 |
| 32 | test_random | 0.574 | 0.571 | 0.565 | -0.9 [-2.5, +0.7] | 0.562 | 0.577 | 3.6 |
| 32 | test_targeted | 0.584 | 0.587 | 0.590 | +0.6 [-0.3, +1.8] | 0.595 | 0.587 | 3.5 |
| all | test_random | 0.536 | 0.563 | 0.559 | +2.3 [-2.4, +7.1] | 0.575 | 0.568 | 4.8 |
| all | test_targeted | 0.578 | 0.573 | 0.577 | -0.1 [-3.1, +2.4] | 0.589 | 0.585 | 5.5 |

## zeroshot_proj (ours = subspace-k4)

| K | split | raw | founder | ours | Δ ours vs raw [95% CI] | PCA | random dir. |
|---|---|---|---|---|---|---|---|
| - | test_random | 0.562 | — | 0.582 | +2.0 [-2.5, +7.4] | 0.585 | 0.547 |
| - | test_targeted | 0.589 | — | 0.593 | +0.5 [-3.9, +4.5] | 0.612 | 0.570 |

## Pre-registered claim rules (section 4.4), at the selection point

| method | K | helps (Δ>0 vs raw and beats both controls, both test sets) | significant vs raw (CI excludes 0) | memory works (≥5% changed and beats zero-shot, both sets) |
|---|---|---|---|---|
| probe | all | False | none |  |
| probe+zeroshot | all | False | none |  |
| tip_adapter | all | False | none | False |
| zeroshot_proj | - | False | none |  |

## Integrity check against the published GATE test tables

| split | run | phase4 | published | match |
|---|---|---|---|---|
| test_random | linear_probe ViT-B-16 face K=1 | 0.2038 | 0.2038 | True |
| test_random | linear_probe+founder ViT-B-16 face K=1 | 0.2557 | 0.2557 | True |
| test_random | linear_probe ViT-B-16 face K=4 | 0.2971 | 0.2971 | True |
| test_random | linear_probe+founder ViT-B-16 face K=4 | 0.3216 | 0.3216 | True |
| test_random | linear_probe ViT-B-16 face K=8 | 0.3341 | 0.3341 | True |
| test_random | linear_probe+founder ViT-B-16 face K=8 | 0.3656 | 0.3656 | True |
| test_random | linear_probe ViT-B-16 face K=16 | 0.3969 | 0.3969 | True |
| test_random | linear_probe+founder ViT-B-16 face K=16 | 0.4363 | 0.4363 | True |
| test_random | linear_probe ViT-B-16 face K=32 | 0.424 | 0.424 | True |
| test_random | linear_probe+founder ViT-B-16 face K=32 | 0.4746 | 0.4746 | True |
| test_random | linear_probe ViT-B-16 face K=all | 0.5796 | 0.5796 | True |
| test_random | linear_probe+founder ViT-B-16 face K=all | 0.4959 | 0.4959 | True |
| test_random | linear_probe+zeroshot ViT-B-16 face K=1 | 0.5681 | 0.5681 | True |
| test_random | linear_probe+zeroshot+founder ViT-B-16 face K=1 | 0.5703 | 0.5703 | True |
| test_random | linear_probe+zeroshot ViT-B-16 face K=4 | 0.5656 | 0.5656 | True |
| test_random | linear_probe+zeroshot+founder ViT-B-16 face K=4 | 0.5715 | 0.5715 | True |
| test_random | linear_probe+zeroshot ViT-B-16 face K=8 | 0.5711 | 0.5711 | True |
| test_random | linear_probe+zeroshot+founder ViT-B-16 face K=8 | 0.5704 | 0.5704 | True |
| test_random | linear_probe+zeroshot ViT-B-16 face K=16 | 0.5717 | 0.5717 | True |
| test_random | linear_probe+zeroshot+founder ViT-B-16 face K=16 | 0.5748 | 0.5748 | True |
| test_random | linear_probe+zeroshot ViT-B-16 face K=32 | 0.5739 | 0.5739 | True |
| test_random | linear_probe+zeroshot+founder ViT-B-16 face K=32 | 0.5755 | 0.5755 | True |
| test_random | linear_probe+zeroshot ViT-B-16 face K=all | 0.6051 | 0.6051 | True |
| test_random | linear_probe+zeroshot+founder ViT-B-16 face K=all | 0.615 | 0.615 | True |
| test_targeted | linear_probe ViT-B-16 face K=1 | 0.2246 | 0.2246 | True |
| test_targeted | linear_probe+founder ViT-B-16 face K=1 | 0.2514 | 0.2514 | True |
| test_targeted | linear_probe ViT-B-16 face K=4 | 0.301 | 0.301 | True |
| test_targeted | linear_probe+founder ViT-B-16 face K=4 | 0.3505 | 0.3505 | True |
| test_targeted | linear_probe ViT-B-16 face K=8 | 0.3431 | 0.3431 | True |
| test_targeted | linear_probe+founder ViT-B-16 face K=8 | 0.3924 | 0.3924 | True |
| test_targeted | linear_probe ViT-B-16 face K=16 | 0.3775 | 0.3775 | True |
| test_targeted | linear_probe+founder ViT-B-16 face K=16 | 0.4423 | 0.4423 | True |
| test_targeted | linear_probe ViT-B-16 face K=32 | 0.4349 | 0.4349 | True |
| test_targeted | linear_probe+founder ViT-B-16 face K=32 | 0.4921 | 0.4921 | True |
| test_targeted | linear_probe ViT-B-16 face K=all | 0.5307 | 0.5307 | True |
| test_targeted | linear_probe+founder ViT-B-16 face K=all | 0.5611 | 0.5611 | True |
| test_targeted | linear_probe+zeroshot ViT-B-16 face K=1 | 0.5821 | 0.5821 | True |
| test_targeted | linear_probe+zeroshot+founder ViT-B-16 face K=1 | 0.5874 | 0.5874 | True |
| test_targeted | linear_probe+zeroshot ViT-B-16 face K=4 | 0.5824 | 0.5824 | True |
| test_targeted | linear_probe+zeroshot+founder ViT-B-16 face K=4 | 0.5871 | 0.5871 | True |
| test_targeted | linear_probe+zeroshot ViT-B-16 face K=8 | 0.5873 | 0.5873 | True |
| test_targeted | linear_probe+zeroshot+founder ViT-B-16 face K=8 | 0.5898 | 0.5898 | True |
| test_targeted | linear_probe+zeroshot ViT-B-16 face K=16 | 0.5884 | 0.5884 | True |
| test_targeted | linear_probe+zeroshot+founder ViT-B-16 face K=16 | 0.5876 | 0.5876 | True |
| test_targeted | linear_probe+zeroshot ViT-B-16 face K=32 | 0.5862 | 0.5862 | True |
| test_targeted | linear_probe+zeroshot+founder ViT-B-16 face K=32 | 0.587 | 0.587 | True |
| test_targeted | linear_probe+zeroshot ViT-B-16 face K=all | 0.6051 | 0.6051 | True |
| test_targeted | linear_probe+zeroshot+founder ViT-B-16 face K=all | 0.6296 | 0.6296 | True |
