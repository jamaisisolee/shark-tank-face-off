# Four-class expression data

Run `python3 scripts/prepare_four_class_data.py` from the repository root to rebuild
these CSVs. The six-class annotation files remain the source of truth. `label_six`
preserves the original annotation; `label` maps neutral → neutral, happy → happy,
surprised → surprised, and angry/sad/fear → negative. `uncertain` is excluded.

| File | Rows | Neutral | Happy | Surprised | Negative | Use |
|---|---:|---:|---:|---:|---:|---|
| `support_pool.csv` | 748 | 438 | 164 | 69 | 77 | Full support pool |
| `support_capped.csv` | 416 | 150 | 120 | 69 | 77 | Capped support set for training trials |
| `validation.csv` | 500 | 310 | 89 | 54 | 47 | Model selection |
| `test_round1_random.csv` | 186 | 87 | 73 | 14 | 12 | Round 1 random test sample |
| `test_targeted.csv` | 620 | 398 | 81 | 76 | 65 | Targeted test sample, reported separately |

`manifest.csv` contains the **2,054 unique definite-label faces** in the full
support pool, validation, and both test samples. The capped support set is a subset
of that manifest. The existing pitch/founder split is preserved; no face is moved
between support, validation, and test. Its `selection_group` column identifies
Round 1 random sampling versus later targeted sampling.

All Round 1–6 labels are adjudicated; every row has `label_source=adjudicated`.
The six-class export contains 2,088 labels from Rounds 1–7. These files were
rebuilt after adjudication. They prepare an exploratory benchmark; no saved model
features or predictions are present in this checkout yet.

Round 7's 18 fear-only positives are excluded from every file here, including
validation and test, because that search kept positives only. The targeted test
sample in Rounds 2–6 was selected using model scores and earlier labels, so its
class mix does not estimate natural prevalence. Report it separately from the
Round 1 random sample. Both test files contain faces from the same held-out
founders, so they are two samples of one test founder group, not independent
replications. Round 1 random test has only 12 negative and 14 surprised faces;
class estimates from it alone will be imprecise.
