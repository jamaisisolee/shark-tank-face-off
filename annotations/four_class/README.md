# Four-class expression data

Run `python3 scripts/prepare_four_class_data.py` from the repository root to rebuild
these CSVs. The six-class annotation files remain the source of truth. `label_six`
preserves the original annotation; `label` maps neutral → neutral, happy → happy,
surprised → surprised, and angry/sad/fear → negative. `uncertain` is excluded.

| File | Rows | Neutral | Happy | Surprised | Negative | Use |
|---|---:|---:|---:|---:|---:|---|
| `support_pool.csv` | 704 | 372 | 165 | 62 | 105 | Full support pool |
| `support_capped.csv` | 437 | 150 | 120 | 62 | 105 | Capped support set for training trials |
| `validation.csv` | 444 | 217 | 95 | 39 | 93 | Model selection |
| `test_round1_random.csv` | 186 | 87 | 73 | 14 | 12 | Round 1 random test sample |
| `test_targeted.csv` | 555 | 281 | 89 | 73 | 112 | Targeted test sample, reported separately |

`manifest.csv` contains the **1,889 unique definite-label faces** in the full
support pool, validation, and both test samples. The capped support set is a subset
of that manifest. The existing pitch/founder split is preserved; no face is moved
between support, validation, and test. Its `selection_group` column identifies
Round 1 random sampling versus later targeted sampling.

Round 1 labels (630 sampled faces, 620 definite) are adjudicated. Rounds 2–6 are
**provisional Jan-file labels** that have not been independently reviewed or
adjudicated. `label_source` marks these `prelabel` versus `adjudicated` on every
row. Rebuild these files after two-annotator adjudication and check the new counts.
These manifests prepare an exploratory benchmark; they are not a frozen reference
set. No model has been trained from them yet.

Round 7's 18 fear-only positives are excluded from every file here, including
validation and test, because that search kept positives only. The targeted test
sample in Rounds 2–6 was selected using model scores and earlier labels, so its
class mix does not estimate natural prevalence. Report it separately from the
Round 1 random sample. Both test files contain faces from the same held-out
founders, so they are two samples of one test founder group, not independent
replications. Round 1 random test has only 12 negative and 14 surprised faces;
class estimates from it alone will be imprecise.
