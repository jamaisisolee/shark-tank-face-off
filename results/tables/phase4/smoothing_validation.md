# Phase 4.3: smoothing over a founder's nearby faces, validation (post-GATE)

Selected on these 500 faces (optimistic). Adopted only if the best option beats 'none' by > 0.01 macro-F1 (pre-registered).

## Selection

| model | window | w_self | validation_macro_F1_none | validation_macro_F1_best | adopted | lam | w_zeroshot | validation_macro_F1 |
|---|---|---|---|---|---|---|---|---|
| zeroshot | shot | 2 | 0.5542 | 0.5776 | True |  |  |  |
| probe+zs+founder | 1 | 2 | 0.5782 | 0.5891 | True | 0.1 | 0.75 | 0.5782 |
| combined | 1 | 4 | 0.6227 | 0.6575 | True |  |  |  |

## Full grid

| split | model | window | w_self | macro_F1 | F1_talking | F1_not_talking | % with ≥1 neighbour | % changed | % fixed | % broken |
|---|---|---|---|---|---|---|---|---|---|---|
| validation | zeroshot | none | 0 | 0.554 | 0.517 | 0.577 |  | 0.0 | 0.0 | 0.0 |
| validation | zeroshot | shot | 1 | 0.535 | 0.519 | 0.535 | 78.8 | 15.6 | 6.4 | 6.6 |
| validation | zeroshot | shot | 2 | 0.578 | 0.525 | 0.618 | 78.8 | 8.4 | 4.8 | 2.0 |
| validation | zeroshot | shot | 4 | 0.575 | 0.523 | 0.615 | 78.8 | 5.4 | 3.2 | 1.2 |
| validation | zeroshot | 1 | 1 | 0.545 | 0.526 | 0.55 | 81.4 | 14.2 | 6.0 | 5.8 |
| validation | zeroshot | 1 | 2 | 0.572 | 0.534 | 0.596 | 81.4 | 8.2 | 4.4 | 2.4 |
| validation | zeroshot | 1 | 4 | 0.569 | 0.528 | 0.592 | 81.4 | 4.2 | 2.6 | 0.8 |
| validation | zeroshot | 2 | 1 | 0.528 | 0.524 | 0.517 | 86.4 | 17.4 | 7.4 | 7.4 |
| validation | zeroshot | 2 | 2 | 0.569 | 0.532 | 0.59 | 86.4 | 9.8 | 5.2 | 2.8 |
| validation | zeroshot | 2 | 4 | 0.575 | 0.54 | 0.603 | 86.4 | 6.4 | 3.8 | 1.6 |
| validation | zeroshot | 4 | 1 | 0.497 | 0.506 | 0.48 | 94.6 | 23.6 | 8.2 | 11.2 |
| validation | zeroshot | 4 | 2 | 0.539 | 0.518 | 0.546 | 94.6 | 16.0 | 6.4 | 6.4 |
| validation | zeroshot | 4 | 4 | 0.565 | 0.535 | 0.581 | 94.6 | 10.6 | 5.0 | 3.6 |
| validation | probe+zs+founder | none | 0 | 0.578 | 0.522 | 0.61 |  | 0.0 | 0.0 | 0.0 |
| validation | probe+zs+founder | shot | 1 | 0.52 | 0.496 | 0.527 | 78.8 | 14.6 | 4.8 | 8.0 |
| validation | probe+zs+founder | shot | 2 | 0.552 | 0.485 | 0.579 | 78.8 | 8.6 | 3.2 | 3.8 |
| validation | probe+zs+founder | shot | 4 | 0.565 | 0.499 | 0.599 | 78.8 | 4.2 | 1.6 | 2.0 |
| validation | probe+zs+founder | 1 | 1 | 0.567 | 0.54 | 0.58 | 81.4 | 13.4 | 5.8 | 6.2 |
| validation | probe+zs+founder | 1 | 2 | 0.589 | 0.542 | 0.605 | 81.4 | 6.2 | 3.4 | 2.0 |
| validation | probe+zs+founder | 1 | 4 | 0.584 | 0.531 | 0.603 | 81.4 | 3.0 | 1.4 | 0.8 |
| validation | probe+zs+founder | 2 | 1 | 0.537 | 0.521 | 0.536 | 86.4 | 16.6 | 6.8 | 7.6 |
| validation | probe+zs+founder | 2 | 2 | 0.557 | 0.505 | 0.576 | 86.4 | 10.6 | 4.4 | 4.2 |
| validation | probe+zs+founder | 2 | 4 | 0.568 | 0.525 | 0.579 | 86.4 | 5.6 | 2.2 | 2.4 |
| validation | probe+zs+founder | 4 | 1 | 0.512 | 0.527 | 0.491 | 94.6 | 24.0 | 9.4 | 11.4 |
| validation | probe+zs+founder | 4 | 2 | 0.55 | 0.519 | 0.552 | 94.6 | 17.6 | 7.8 | 7.0 |
| validation | probe+zs+founder | 4 | 4 | 0.567 | 0.524 | 0.582 | 94.6 | 10.6 | 4.8 | 4.0 |
| validation | combined | none | 0 | 0.623 | 0.591 | 0.637 |  | 0.0 | 0.0 | 0.0 |
| validation | combined | shot | 1 | 0.596 | 0.578 | 0.573 | 78.8 | 15.8 | 6.0 | 7.0 |
| validation | combined | shot | 2 | 0.632 | 0.598 | 0.633 | 78.8 | 10.2 | 4.6 | 3.6 |
| validation | combined | shot | 4 | 0.641 | 0.613 | 0.648 | 78.8 | 5.2 | 3.0 | 1.2 |
| validation | combined | 1 | 1 | 0.613 | 0.587 | 0.615 | 81.4 | 14.0 | 5.8 | 5.6 |
| validation | combined | 1 | 2 | 0.639 | 0.614 | 0.637 | 81.4 | 8.0 | 4.2 | 2.4 |
| validation | combined | 1 | 4 | 0.658 | 0.639 | 0.653 | 81.4 | 3.8 | 3.0 | 0.2 |
| validation | combined | 2 | 1 | 0.595 | 0.588 | 0.576 | 86.4 | 17.2 | 6.4 | 7.4 |
| validation | combined | 2 | 2 | 0.634 | 0.602 | 0.641 | 86.4 | 11.8 | 5.4 | 3.8 |
| validation | combined | 2 | 4 | 0.651 | 0.619 | 0.655 | 86.4 | 6.2 | 3.6 | 1.0 |
| validation | combined | 4 | 1 | 0.563 | 0.549 | 0.575 | 94.6 | 23.0 | 7.4 | 11.0 |
| validation | combined | 4 | 2 | 0.607 | 0.563 | 0.636 | 94.6 | 16.0 | 6.0 | 6.6 |
| validation | combined | 4 | 4 | 0.629 | 0.598 | 0.647 | 94.6 | 10.8 | 5.0 | 3.6 |
