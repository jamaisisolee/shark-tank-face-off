# Next steps

_Updated 17 November 2026, after the final label export._

## What is finished

- All seven labelling rounds are complete. Cecilia's decisions for Rounds 2–7 have been combined with Round 1 in `annotations/expression_labels.csv`: **2,088 final six-class labels**, one per face.
- The four-class benchmark has been rebuilt using only adjudicated labels: **748 support**, **500 validation**, **186 Round 1 random test**, and **620 later targeted test** faces. The 2,054 benchmark faces have no founder overlap between support, validation, and test. The positive-only Round 7 search is excluded.
- The 56 pitches have yielded **16,792 matched crops in each of two views**: `data/crops/` (face with a little surrounding context) and `data/crops_wide/` (head, shoulders, and upper chest). The CLIP, Tip-Adapter, and EmoNet scripts are present, but this checkout has no saved `data/features/` or `data/predictions/` yet. The current model scripts read the face view; the wider-view comparison is not implemented yet.

## 1. Generate model outputs — next action

Run the computer vision methods on the face crops. These are pretrained models; Tip-Adapter adapts CLIP with a labelled feature cache, so long neural-network training is not part of the planned method.

1. Run `scripts/clip_features.py` for RN50 and ViT-B-16 on the face crops. It should save one indexed feature vector per crop in `data/features/`. Extend the script to take a crop-view argument and save separate indexed features for the wider crops, so the two views cannot overwrite each other.
2. Run `scripts/clip_zeroshot.py` and `scripts/clip_tip_adapter.py` using those features. Tip-Adapter evaluates K = 1, 4, 8, 16, and 32 support faces per class over repeated draws, plus an **all** setting that caches the full 748-face support pool (see below). `clip_tip_adapter.py` currently stops at K = 16 and must be extended for K = 32 and all.
3. Run `scripts/emonet_predict.py`, then `scripts/emonet_map.py`, to get four-class EmoNet predictions.
4. Check that each view covers the same face IDs and that every validation face has predictions. A small smoke test is useful before each full run. The current inference scripts select CUDA or CPU; on this Mac they use CPU unless MPS support is added.

`data/` is excluded from Git, so model features and predictions are local generated files. They can be regenerated from the crops and scripts. No new labels are needed for this step.

## 2. Choose settings on validation founders

Compare zero-shot CLIP, Tip-Adapter, and EmoNet on the **validation set only**. Use macro-F1 as the primary score, with per-class precision, recall, and confusion matrices. For Tip-Adapter, compare support sizes and repeated draws, choose the CLIP backbone and alpha/beta values, and record the choices. Support examples must come from support founders. For K = 1–32, use at most two faces per founder per class; rare classes can run out of eligible faces before K = 32, in which case all eligible faces are used and the actual count is reported. The **all** setting uses every support-pool face with no per-founder cap. It is a single deterministic cache, so it has no draw-to-draw spread. It remains person-disjoint because no support founder appears in validation or test.

Write the chosen settings and the rule for selecting the downstream model in `EXECUTION_PLAN.md` **before viewing final test metrics**. The current scripts print some validation scores; a shared evaluation script still needs to be completed so every method is scored in the same way.

## 3. Evaluate RQ1's two parts

### Part A: Which expression method works best on unseen founders?

Run the fixed methods on held-out **test founders**. Compare Tip-Adapter with zero-shot CLIP and EmoNet, and show how Tip-Adapter changes with K = 1, 4, 8, 16, 32, and all support examples per class. K = 1–16 answers the proposal's few-shot question; K = 32 and all show whether more in-domain labels keep helping or plateau. Report macro-F1, per-class results, confusion matrices, and 95% confidence intervals that resample founders rather than individual frames. Report Tip-Adapter's mean and spread across support draws.

Report the **Round 1 random test sample** and the **later targeted test sample** separately. The targeted faces were selected partly using model scores, so their class mix does not represent natural prevalence. Both samples come from the same held-out founder group.

Inspect errors by talking, turned, occluded, blur, and face size.

### Part B: Does the wider crop help?

Compare the face crop with the wider head-and-shoulders crop using the **same face IDs, labels, founder splits, and model settings**. In the saved data, the face view is a square 1.5 times the detected face box; the wider view is 3 times the box and shifted downward to show shoulders and upper chest. Measure whether that extra visual context helps or hurts expression recognition on unseen founders. Run the comparison for the applicable CLIP/Tip-Adapter methods; document any model that cannot be compared fairly across both views.

### Robustness check: Identity leakage

Compare a random-crop split, where the same founder can appear on both sides, with a person-disjoint split. Measure how much the random split exaggerates performance. Keep the person-disjoint result as the headline result. This check supports both parts of RQ1.

## 4. Analyse funding outcomes (RQ2)

Before looking at funding results, record the chosen video window, outcomes, expression features, business covariates, minimum usable shots per founder, cross-validation scheme, and metrics in `EXECUTION_PLAN.md`. Exclude `post_decision` faces from predictors.

Score founder faces with the frozen model and aggregate **face → shot → founder → pitch** so repeated frames do not count as independent pitches. Compare a business-only baseline (M0), business plus smiling (M1), and the prespecified additional expressions (M2). With 56 pitches, report this as exploratory and avoid causal claims.

## 5. Finish the hand-in

- Update `EXECUTION_PLAN.md` with the completed label counts and actual model results; its old pipeline status is stale.
- Write the methods, model comparisons, **face versus wider-crop comparison**, uncertainty, leakage check, error examples, funding analysis, licences, and limitations in the report. Describe visible expressions, not verified internal emotions.
- Replace the placeholder `README.md` with setup and run instructions, then prepare the slides. Commit the verified labels, code, and small result tables. Keep large `data/` outputs outside Git unless the hand-in instructions require them.
