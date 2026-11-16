# Capped support training subset

`annotations/support_train_capped.csv` is a prepared six-class support-only training
manifest. **No benchmark model currently consumes this file or has been trained with it.**
It contains 441 definite-label faces. It excludes `uncertain`, caps neutral at
150 and happy at 120, and retains every surprised (62), angry (33), sad (49), and fear
(27) support face. The original 708 definite support labels remain available for the
uncapped comparison. Validation and test sets are unchanged.

`scripts/make_support_train_subset.py` rebuilds the manifest deterministically from all
seven sample files. For a capped class, it takes one face per founder per pass, using a
stable hash to choose order. This keeps founder coverage broad while avoiding a cap
dominated by a few heavily sampled founders.

The `label_source` column distinguishes adjudicated labels from provisional Jan rows
(`prelabel`) that have not yet been independently human-reviewed. The current subset has 198
adjudicated and 243 pre-labels. Rebuild it after two-annotator adjudication; final labels take
precedence automatically when they are present in `annotations/expression_labels.csv`.

If a support-based model is implemented, compare the capped and uncapped support sets using
the **same untouched validation set**.
Choose training settings using validation macro-F1 and per-class precision/recall, then
evaluate once on the unchanged test set. Do not interpret the model-selected test sample
as natural expression prevalence.
