# Results

The tables and plots behind every result in the report, so each number can be checked without
the (copyrighted, git-ignored) footage. The original models were scored after the validation
GATE (20 Nov). Phase 4 settings were frozen later and scored in one separate test run. Test-set
numbers were not used to choose those settings.

Macro-F1 is the main metric. 95% confidence intervals come from a bootstrap over **founders**
(people), not faces, because faces of the same person are not independent (`scripts/evaluate.py`).
Random test = 186 faces / 27 founders; targeted test = 620 faces.

## How to rebuild

```bash
uv run python scripts/plot_k_curve.py        # figures/k_curve*.png
uv run python scripts/plot_identity_norm.py  # figures/identity_norm.png + tables/identity_norm.*
uv run python scripts/plot_confusion.py      # figures/confusion_test_*.png
uv run python scripts/plot_feature_map.py    # figures/feature_map.png, tables/feature_map.*
uv run python scripts/human_vs_model.py      # figures/human_vs_model.png, tables/human_vs_model*
uv run python scripts/leakage_norm.py        # figures/leakage_norm.png, tables/leakage_norm.* (after the leakage_check.py runs in its docstring)
uv run python scripts/export_results.py      # copies tables + PNGs into this folder
```

The upstream tables are made by the pipeline (they need the features and predictions in `data/`):
`rescore_validation.py` and `evaluate.py` (scores), `leakage_check.py`, `error_analysis.py` and `rq2.py`.

## Figures

| File | Shows | Report |
|---|---|---|
| `figures/k_curve.png` | Test macro-F1 against the number of labelled examples per class K (ViT-B/16). Tip-Adapter stays flat at the zero-shot level, while the linear probe improves with K | §5 Number of shots |
| `figures/k_curve_backbones.png` | The same for RN50 and ViT-B/16 | Appendix |
| `figures/identity_norm.png` | Removing each founder's average face (ours) compared with three controls: none, global mean and random founder | §5 Identity normalisation |
| `figures/confusion_test_targeted.png` | Row-normalised confusion matrices for zero-shot CLIP, EmoNet and the combined model on the targeted test | §5 Error analysis |
| `figures/confusion_test_random.png` | The same on the random test | Appendix |
| `figures/phase4_k_sweep.png` | Phase 4 (post-GATE, validation): macro-F1 against the number k of directions removed. Compares identity directions (ours) with top-variance (PCA) and random directions, for the probe, probe + zero-shot, Tip-Adapter and zero-shot with projected text | §5 Extension |
| `figures/feature_map.png` | B2.6 (support faces only): 2D PCA of the CLIP features, raw vs founder mean removed vs identity directions removed (k = 44), coloured by founder (six largest, as letters A–F) and by expression. Each panel states the nearest-neighbour and variance-explained numbers computed in the full 512-D space | §5 Diagnosis; poster |
| `figures/human_vs_model.png` | B2.9: Cohen's κ between the two annotators vs between each model and one annotator (zero-shot CLIP, EmoNet, combined model), Round 1 faces of the random test and validation, founder-bootstrap CIs | §5 Evaluation; poster |
| `figures/leakage_norm.png` | B2.7: how much a random split inflates the linear probe, with no normalisation, founder mean (ours) and the two controls, K = 16 and K = all | §5 Identity leakage; poster |

## Tables

| Folder / file | What it is | Report |
|---|---|---|
| `tables/eval/headline/<split>/` | Main comparison: zero-shot RN50 and ViT-B/16, EmoNet (raw and calibrated), zero-shot + EmoNet, combined model. Differences are against zero-shot ViT-B/16 | Tab. `main` |
| `tables/eval/tip_adapter/<split>/` | Tip-Adapter for every backbone, K and identity normalisation (mean ± SD over 10 support draws) | §5 K-curve, identity normalisation |
| `tables/eval/linear_probe/<split>/` | Linear probe, alone and combined with zero-shot, for every K and normalisation | §5 K-curve, identity normalisation |
| `tables/eval/zeroshot_views/<split>/` | Zero-shot CLIP on face vs wide crops. The face-vs-wide comparison for Tip-Adapter and the probe is in their own folders | Appendix, Tab. `crop_app` |
| `tables/eval/validation/` | The validation scores the GATE settings were chosen from | Supporting (GATE) |
| `tables/identity_norm.{csv,md,tex}` | Numbers in `identity_norm.png`; the `.tex` file is ready for `\input` | §5 Identity normalisation |
| `tables/phase4/memory_validation_*.{csv,md}` | Phase 4.2 (post-GATE, validation only): GATE memory voting vs standardised-softmax voting, with the share of predictions the memory changes, fixes and breaks. Written by `scripts/phase4_memory.py` | §5 Extension (post-GATE) |
| `tables/phase4/subspace_*` | Phase 4.1 (post-GATE, validation only): the k sweep for every feature version and method, the selected (k, re-centring) per method, and K curves at those settings with matched controls. Written by `scripts/phase4_identity_subspace.py` | §5 Extension (post-GATE) |
| `tables/phase4/smoothing_validation.{csv,md}` | Phase 4.3 (post-GATE, validation only): each face's prediction averaged with the same founder's faces in the same shot or within ±1–4 s, for zero-shot, probe + zero-shot and the combined model. Includes the talking subgroup and the share of predictions changed, fixed and broken. Written by `scripts/shot_smoothing.py` | §5 Extension (post-GATE) |
| `tables/identity_diagnostic.{csv,md,tex}` | Why the memory fails (B2.5; support + validation only). For each feature version: pairwise cosines by founder × expression, nearest-neighbour same-person and same-expression rates, the memory's 1-NN vote accuracy and macro-F1, and the share of feature variance explained by founder vs expression, against a permutation baseline. Written by `scripts/identity_diagnostic.py` | §5 Diagnosis; Tab. mechanism |
| `tables/feature_map.{csv,md}` | The numbers printed on `figures/feature_map.png` (748 support faces, 512-D): same person / same expression as the nearest face, η² founder and expression, and the share of variance the 2D picture keeps. Written by `scripts/plot_feature_map.py` | §5 Diagnosis; poster |
| `tables/human_vs_model.{csv,md}`, `tables/human_vs_model_agreement.csv` | Is the model as good as a second human (B2.9)? κ with one annotator and the paired difference to human–human κ; agreement with the adjudicated label (inflated for the humans, who agreed it); model accuracy on faces the humans agreed vs disagreed on; how often each rater uses each class. Frozen predictions only. Written by `scripts/human_vs_model.py` | §5 Evaluation |
| `tables/phase4/test/` and `tables/phase4/smoothing_test*` | **Phase 4 single test run (post-GATE)**: identity directions, memory voting, zero-shot projection and smoothing against matched controls. Founder-bootstrap CIs, paired Δ vs raw, the pre-registered claim verdicts, and a check that 48 baseline runs reproduce the published tables. Written by `scripts/phase4_test.py` and `scripts/shot_smoothing.py --test` | §5 Extension (post-GATE) |
| `tables/leakage/` | The same models with a random split versus a person-disjoint split. Scored on validation-sized data only (the test set is never used). `_a1_b5.5` = Tip-Adapter at α 1, β 5.5; `_gate` = at the GATE α/β; suffix `_founder`/`_global`/`_random` = identity normalisation (B2.7). Re-run 27 Nov with the frozen prompts (the 19 Nov Tip-Adapter rows used the original prompts) | §5 Identity leakage |
| `tables/leakage_norm.{csv,md}` | B2.7: does identity normalisation reduce leakage? Inflation (random − person-disjoint) per normalisation and K, with the paired difference to `none` (95% t-interval over 10 seeds). Written by `scripts/leakage_norm.py` | §5 Identity leakage |
| `tables/error_analysis/<split>/` | Macro-F1 by subgroup (talking, turned head, occluded, sharpness, face size), per-class recall, and confusion counts | §5 Error analysis |
| `tables/rq2/frozen_{primary,presentation}.*` | RQ2: does the frozen model's emotion score help predict a deal (ROC-AUC, 56 pitches, exploratory). `primary` uses faces from the presentation + Q&A; `presentation` uses the presentation only (robustness check) | Tab. `rq2` |

In `eval/`, each `<split>` folder holds `summary.md` (readable), `metrics.csv` (one row per run),
`per_class.csv` and `confusion.csv`.

## Deliberately not included

- **Face crops and face grids**: they show frames from copyrighted TV footage.
- **Per-pitch RQ2 data** (`rq2/*_pitches.csv`): one row per identifiable pitch, i.e. data about
  real people rather than a result.
- **PDF figures**: the vector versions are kept with the report.
- **Pipeline self-tests** on fake data (`leakage/SYNTHETIC_*`, `rq2/PLACEHOLDER_*`).
