# Results

The tables and plots behind every result in the report, so each number can be checked without
the (copyrighted, git-ignored) footage. The original models were scored after the validation
GATE (20 Nov). Phase 4 settings were frozen later and scored in one separate test run. Test-set
numbers were not used to choose those settings.

Macro-F1 is the main metric. 95% confidence intervals come from a bootstrap over **founders**
(people), not faces, because faces of the same person are not independent (`scripts/evaluate.py`).
Random test = 186 faces / 27 founders; targeted test = 620 faces.

## Reproduce the report

Every figure and table of the [report](../paper_final_public/main.pdf) is listed below with the
committed file it reads and the script that wrote that file. Rebuild all report figures from a
fresh clone with

```bash
uv run python scripts/plot_paper.py --public   # paper_final_public/figures/*.pdf + figures/report/*.png
```

It reads only committed files, except the feature map (Fig. 4), which also needs the CLIP features
in the git-ignored `data/` and is skipped without them. The rebuilt figures are identical to the
committed ones. Scripts marked † need the private `data/` folder (frames, features or per-face
predictions); their outputs are committed here so the numbers can still be checked.

| Report | Shows | Committed numbers | Written by |
|---|---|---|---|
| Fig. 1 | CLIP similarity: same person vs same expression | `tables/paper_figure_inputs.json` (`hero`) | `plot_poster.py` † |
| Fig. 2 | Pipeline | Counts typed into `plot_paper.py` | — |
| Fig. 3 | Label counts per set | `../annotations/four_class/manifest.csv` | `prepare_four_class_data.py` |
| Tab. 1 | Main comparison on the test founders | `tables/eval/headline/`, `tables/eval/linear_probe/` | `phase3_test_predictions.py` †, `evaluate.py` † |
| Fig. 4 | Feature map, raw vs founder mean removed | `tables/feature_map.*` | `plot_feature_map.py` † |
| Tab. 2 | Identity in the features, per feature version | `tables/identity_diagnostic.*`, `tables/eval/linear_probe/`, `tables/leakage_norm.*` | `identity_diagnostic.py` †, `evaluate.py` †, `leakage_norm.py` † |
| Fig. 5, Tab. A3 | Few-shot learning curves | `tables/eval/linear_probe/`, `tables/eval/tip_adapter/` | `phase3_test_predictions.py` †, `evaluate.py` † |
| Fig. 6, Tab. A4 | Inflation from a random split | `tables/leakage_norm.*`, `tables/leakage/` | `leakage_check.py` †, `leakage_norm.py` † |
| Tab. A1, A2 | Implementation details, changes from the proposal | [`EXECUTION_PLAN.md`](../EXECUTION_PLAN.md) | — |
| Fig. A1 | Main results chart | `tables/eval/{headline,linear_probe,tip_adapter}/` | `evaluate.py` † |
| Fig. A2 | Talking faces called surprised | `tables/paper_figure_inputs.json` (`talking`) | `plot_poster.py` † |
| Fig. A3 | Confusion matrices | `tables/eval/headline/<split>/confusion.csv` | `evaluate.py` † |
| Fig. A4 | Model vs second human (κ) | `tables/human_vs_model.*` | `human_vs_model.py` † |
| Tab. A5 | Macro-F1 by subgroup | `tables/error_analysis/<split>/` | `error_analysis.py` † |
| Tab. A6 | Face vs wide crop | `tables/eval/{zeroshot_views,tip_adapter,linear_probe}/` | `evaluate.py` † |
| Tab. A7 | Post-GATE extensions, single test run | `tables/phase4/test/`, `tables/phase4/smoothing_test*` | `phase4_test.py` †, `shot_smoothing.py --test` † |
| Tab. A8 | Funding outcomes (RQ2) | `tables/rq2/frozen_*` | `rq2.py` † |

The full pipeline order, with the frozen settings of every run, is in
[`EXECUTION_PLAN.md`](../EXECUTION_PLAN.md) and the [scripts guide](../scripts/README.md).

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

`figures/report/` holds every figure of the report as a PNG (same names as the PDFs in
`paper_final_public/figures/`), written by `scripts/plot_paper.py --public`. The qualitative
figures (Fig. 1 teaser and Fig. A2 errors) keep their numbers and labels, but each face is replaced
by a grey placeholder because the frames are copyrighted.

| File | Shows | Report |
|---|---|---|
| `figures/k_curve.png` | Test macro-F1 against the number of labelled examples per class K (ViT-B/16). Tip-Adapter stays flat at the zero-shot level, while the linear probe improves with K | §5 Number of shots |
| `figures/k_curve_backbones.png` | The same for RN50 and ViT-B/16 | Appendix |
| `figures/identity_norm.png` | Removing each founder's average face (ours) compared with three controls: none, global mean and random founder | §5 Identity normalisation |
| `figures/confusion_test_targeted.png` | Row-normalised confusion matrices for zero-shot CLIP, EmoNet and the combined model on the targeted test | §5 Error analysis, Fig. A3 |
| `figures/confusion_test_random.png` | The same on the random test | Appendix |
| `figures/phase4_k_sweep.png` | Phase 4 (post-GATE, validation): macro-F1 against the number k of directions removed. Compares identity directions (ours) with top-variance (PCA) and random directions, for the probe, probe + zero-shot, Tip-Adapter and zero-shot with projected text | §5 Extension |
| `figures/feature_map.png` | B2.6 (support faces only): 2D PCA of the CLIP features, raw vs founder mean removed vs identity directions removed (k = 44), coloured by founder (six largest, as letters A–F) and by expression. Each panel states the nearest-neighbour and variance-explained numbers computed in the full 512-D space | §5 Diagnosis; poster |
| `figures/human_vs_model.png` | B2.9: Cohen's κ between the two annotators vs between each model and one annotator (zero-shot CLIP, EmoNet, combined model), Round 1 faces of the random test and validation, founder-bootstrap CIs | §5 Evaluation; poster |
| `figures/leakage_norm.png` | B2.7: how much a random split inflates the linear probe, with no normalisation, founder mean (ours) and the two controls, K = 16 and K = all | §5 Identity leakage; poster |

## Tables

| Folder / file | What it is | Report |
|---|---|---|
| `tables/eval/headline/<split>/` | Main comparison: zero-shot RN50 and ViT-B/16, EmoNet (raw and calibrated), zero-shot + EmoNet, combined model. Differences are against zero-shot ViT-B/16 | Tab. 1 |
| `tables/eval/tip_adapter/<split>/` | Tip-Adapter for every backbone, K and identity normalisation (mean ± SD over 10 support draws) | §5 K-curve, identity normalisation |
| `tables/eval/linear_probe/<split>/` | Linear probe, alone and combined with zero-shot, for every K and normalisation | §5 K-curve, identity normalisation |
| `tables/eval/zeroshot_views/<split>/` | Zero-shot CLIP on face vs wide crops. The face-vs-wide comparison for Tip-Adapter and the probe is in their own folders | Tab. A6 |
| `tables/eval/validation/` | The validation scores the GATE settings were chosen from | Supporting (GATE) |
| `tables/identity_norm.{csv,md,tex}` | Numbers in `identity_norm.png`; the `.tex` file is ready for `\input` | §5 Identity normalisation |
| `tables/phase4/memory_validation_*.{csv,md}` | Phase 4.2 (post-GATE, validation only): GATE memory voting vs standardised-softmax voting, with the share of predictions the memory changes, fixes and breaks. Written by `scripts/phase4_memory.py` | §5 Extension (post-GATE) |
| `tables/phase4/subspace_*` | Phase 4.1 (post-GATE, validation only): the k sweep for every feature version and method, the selected (k, re-centring) per method, and K curves at those settings with matched controls. Written by `scripts/phase4_identity_subspace.py` | §5 Extension (post-GATE) |
| `tables/phase4/smoothing_validation.{csv,md}` | Phase 4.3 (post-GATE, validation only): each face's prediction averaged with the same founder's faces in the same shot or within ±1–4 s, for zero-shot, probe + zero-shot and the combined model. Includes the talking subgroup and the share of predictions changed, fixed and broken. Written by `scripts/shot_smoothing.py` | §5 Extension (post-GATE) |
| `tables/identity_diagnostic.{csv,md,tex}` | Why the memory fails (B2.5; support + validation only). For each feature version: pairwise cosines by founder × expression, nearest-neighbour same-person and same-expression rates, the memory's 1-NN vote accuracy and macro-F1, and the share of feature variance explained by founder vs expression, against a permutation baseline. Written by `scripts/identity_diagnostic.py` | §5 Diagnosis; Tab. 2 |
| `tables/feature_map.{csv,md}` | The numbers printed on `figures/feature_map.png` (748 support faces, 512-D): same person / same expression as the nearest face, η² founder and expression, and the share of variance the 2D picture keeps. Written by `scripts/plot_feature_map.py` | §5 Diagnosis; poster |
| `tables/human_vs_model.{csv,md}`, `tables/human_vs_model_agreement.csv` | Is the model as good as a second human (B2.9)? κ with one annotator and the paired difference to human–human κ; agreement with the adjudicated label (inflated for the humans, who agreed it); model accuracy on faces the humans agreed vs disagreed on; how often each rater uses each class. Frozen predictions only. Written by `scripts/human_vs_model.py` | §5 Evaluation |
| `tables/phase4/test/` and `tables/phase4/smoothing_test*` | **Phase 4 single test run (post-GATE)**: identity directions, memory voting, zero-shot projection and smoothing against matched controls. Founder-bootstrap CIs, paired Δ vs raw, the pre-registered claim verdicts, and a check that 48 baseline runs reproduce the published tables. Written by `scripts/phase4_test.py` and `scripts/shot_smoothing.py --test` | §5 Extension (post-GATE) |
| `tables/leakage/` | The same models with a random split versus a person-disjoint split. Scored on validation-sized data only (the test set is never used). `_a1_b5.5` = Tip-Adapter at α 1, β 5.5; `_gate` = at the GATE α/β; suffix `_founder`/`_global`/`_random` = identity normalisation (B2.7). Re-run 27 Nov with the frozen prompts (the 19 Nov Tip-Adapter rows used the original prompts) | §5 Identity leakage |
| `tables/leakage_norm.{csv,md}` | B2.7: does identity normalisation reduce leakage? Inflation (random − person-disjoint) per normalisation and K, with the paired difference to `none` (95% t-interval over 10 seeds). Written by `scripts/leakage_norm.py` | §5 Identity leakage |
| `tables/error_analysis/<split>/` | Macro-F1 by subgroup (talking, turned head, occluded, sharpness, face size), per-class recall, and confusion counts | §5 Error analysis |
| `tables/paper_figure_inputs.json` | The numbers drawn in Fig. 1 (CLIP cosine similarities over 1,248 support + validation faces) and Fig. A2 (share of neutral test faces called surprised, talking vs silent). Computed by `scripts/plot_poster.py` from the features and frozen predictions; read by `scripts/plot_paper.py` | Fig. 1, Fig. A2 |
| `tables/rq2/frozen_{primary,presentation}.*` | RQ2: does the frozen model's emotion score help predict a deal (ROC-AUC, 56 pitches, exploratory). `primary` uses faces from the presentation + Q&A; `presentation` uses the presentation only (robustness check) | Tab. A8 |

In `eval/`, each `<split>` folder holds `metrics.csv` (one row per run, including founder-bootstrap
confidence intervals), `per_class.csv` and `confusion.csv`. Run `scripts/evaluate.py` to print a
readable summary without adding another copy to the repository.

## Interpretation and corrections

The later analyses were pre-registered in [`EXECUTION_PLAN.md`](../EXECUTION_PLAN.md) before
the single Phase 4 test run. CLIP's face features encode founder identity strongly: founder
explains 65% of feature variance on support and validation faces, versus 2% for expression.
The nearest other face belongs to the same person 99% of the time, despite coming from a
different shot. The Tip-Adapter memory's nearest-neighbour vote is correct 44% of the time,
below the 62% neutral-class baseline. Founder-mean normalisation reduces founder variance to
7% and same-person neighbours to 51%; the global-mean and random-founder controls do not.
See `tables/identity_diagnostic.*` and `tables/feature_map.*`.

For the linear probe, founder-mean normalisation reduces random-split inflation from +4.1 to
−1.8 F1 points at K = 16, and from +8.9 to +2.7 at K = all. Its paired reductions are
−5.9 [−9.5, −2.4] and −6.3 [−8.5, −4.0] points respectively; controls do not show the same
effect (`tables/leakage_norm.*`). On the targeted test, the K = 16 probe improves from 0.377
to 0.442, paired Δ +6.5 [+2.8, +9.5] points. The K = all combined probe and zero-shot
comparison, 0.605 to 0.630, has paired Δ +2.5 [−1.8, +6.5]: its interval includes zero.
The Phase 4 identity-direction, memory-rescaling, and smoothing claims did not beat their
matched controls on test (`tables/phase4/test/summary.md`). Validation gains for those
variants did not transfer. The learned identity directions reduce founder variance among
support founders to 7%, but to only 30% when new validation founders are included.

On 163 random-test faces labelled in Round 1 by both annotators, the combined model's κ
with one annotator is 0.58 [0.49, 0.66], compared with human–human κ 0.53 [0.44, 0.62].
The paired difference is +0.05 [−0.05, +0.15]; this does not establish superiority. The
combined model is correct on 85% of faces where annotators agreed and 52% where they
disagreed (`tables/human_vs_model.*`). The six-class κ of 0.45 over all 630 Round 1 faces
and four-class κ of 0.53 on this random-test subset refer to different populations and label
sets and must not be interchanged.

Two result-version details matter when citing the work. Earlier Tip-Adapter leakage numbers
used original prompts; the frozen-prompt rerun gives K = 16 −0.1 ± 3.9 points and K = all
+6.5 ± 2.6 points, not the earlier +0.2 and +8.1 (`tables/leakage/`). The GATE table's
combined-model validation score of 0.627 belongs to a later 19 November run; the frozen
predictions used for the published test scores and RQ2 scored 0.623 on validation. The
[`EXECUTION_PLAN.md`](../EXECUTION_PLAN.md) records the two run IDs and the unresolved
settings difference.

## Deliberately not included

- **Face crops and face grids**: they show frames from copyrighted TV footage. The report figures
  in `figures/report/` show placeholders instead.
- **Per-pitch RQ2 data** (`rq2/*_pitches.csv`): one row per identifiable pitch, i.e. data about
  real people rather than a result.
- **PDF figures**: the vector versions are kept with the report.
- **Pipeline self-tests** on fake data (`leakage/SYNTHETIC_*`, `rq2/PLACEHOLDER_*`).
