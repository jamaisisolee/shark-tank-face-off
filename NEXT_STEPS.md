# Next steps

_Updated 17 November 2026, after the final label export._

## What is finished

- All seven labelling rounds are complete. Cecilia's decisions for Rounds 2–7 have been combined with Round 1 in `annotations/expression_labels.csv`: **2,088 final six-class labels**, one per face.
- The four-class benchmark has been rebuilt using only adjudicated labels: **748 support**, **500 validation**, **186 Round 1 random test**, and **620 later targeted test** faces. The 2,054 benchmark faces have no founder overlap between support, validation, and test. The positive-only Round 7 search is excluded.
- The 56 pitches have yielded **16,792 matched crops in each of two views**: `data/crops/` (face with a little surrounding context) and `data/crops_wide/` (head, shoulders, and upper chest). The CLIP, Tip-Adapter, and EmoNet scripts are present, but this checkout has no saved `data/features/` or `data/predictions/` yet. The current model scripts read the face view; the wider-view comparison is not implemented yet.

## Team plan and split (agreed 18 November 2026)

This follows [`TOP_MARKS_PLAN.md`](TOP_MARKS_PLAN.md) and adds two extensions: Tip-Adapter K = 32/all, and a face vs wide-crop comparison.
The numbered sections below this plan give the method details.

**Owners.** **Cecilia:** models and the method extension. **Jan:** robustness and analysis. **Alissa:** evaluation, RQ2, and assembling the paper.

**Order.** Phase 0 → features exist → validation → **GATE: chosen settings written in `EXECUTION_PLAN.md`** → test, run once → frozen model → RQ2 → write-up.
Within each phase, the three people work in parallel.

### Phase 0: today, before anything else

| # | Task | Who |
|---|---|---|
| 0.1 | Push `jan-data-prep` and open a PR to `main`, so everyone works from the same plan and label files | Jan |
| 0.2 | Freeze the labels. Check that `alissa.csv` round values are correct and that `four_class/` was rebuilt from the final adjudication. Tag `labels-v1` | Alissa + Jan |
| 0.3 | Send the crops privately (`data/crops/` 371 MB, `data/crops_wide/` 411 MB), never through Git. Also send `data/external/shark_tank_us.csv` (funding metadata) | Jan → Cecilia, Alissa |
| 0.4 | 30-minute team meeting. Agree: the extension (identity-normalised Tip-Adapter + controls); D1 (proposed: presentation + Q&A primary); D2 (scope RQ2 to 56 pitches); D5 (ethics and licences); the labelling wording (§5 of TOP_MARKS_PLAN); one predictions file format; main text vs appendix | everyone |

Suggested predictions format, one CSV per method:
`face_id, view, method, backbone, K, seed, p_neutral, p_happy, p_surprised, p_negative, pred`.

Proposed scope, main text: zero-shot vs Tip-Adapter vs EmoNet, the K curve, leakage, the identity extension with its control, the linear probe, and the error analysis.
Appendix: K = 32/all, face vs wide crop, the other ablations, extra face grids.
Not planned: smoothing predictions within a shot (optional second extension in TOP_MARKS_PLAN §3A). Add it only if time is left after Phase 3.

### Phase 1: parallel work, starts now (needs no model outputs)

**Cecilia**
1. In `clip_features.py`, `clip_zeroshot.py`, and `clip_tip_adapter.py`: add `--view face|wide`, with the view in every output filename; add MPS support; add K = 32 and K = all to Tip-Adapter.
2. Identity normalisation: an option that subtracts the founder's mean CLIP feature, plus controls that subtract a random other founder's mean or the global mean. Founder means come from that founder's unlabelled faces only.
3. Linear-probe script: logistic regression trained on the same K support faces and draws as Tip-Adapter, including K = 32 and **K = all**. K = all trains on all 748 support faces with class weights; this is the "use all the labelled data" result.
4. Smoke test with `--limit`. Then run CLIP features for RN50 and ViT-B/16 on both views, and EmoNet on the face view only.

**Jan**
1. Leakage-check code (H1c): a random face split, where the same founder can appear in both training and test, vs the person-disjoint split, using the same method and settings. Models: Tip-Adapter at the GATE settings (main) and the linear probe; zero-shot CLIP and EmoNet never see our labelled faces, so leakage cannot affect them.
2. Error-analysis code: results broken down by the talking, turned, and occluded tags, blur, and face size. Face-grid figure code showing the true label and each model's prediction. Models for both: zero-shot CLIP, Tip-Adapter (chosen K), Tip-Adapter + identity normalisation, EmoNet; linear probe optional.
3. ✅ Founder-identification error rate for the report: 6 of 128 person rows changed (4.7%), recount confirmed 18 Nov.
4. Pipeline figure: episode → frames → faces → founders → crops → labels → models (+ extension) → funding.

**Alissa**
1. `scripts/evaluate.py`: one scorer for every predictions file. Macro-F1, per-class precision and recall, confusion matrix, and 95% CIs from a bootstrap that resamples founders. Mean and spread over Tip-Adapter draws. Random and targeted test sets reported separately. Build and test it on fake predictions.
2. Write the RQ2 plan into `EXECUTION_PLAN.md` **before looking at any funding result**: window, outcomes, features, covariates, minimum shots per founder, CV scheme, and metrics.
3. RQ2 code: aggregate face → shot → founder → pitch, leaving out `post_decision` faces; fit M0/M1/M2 with season-aware CV. Run it end to end on placeholder scores.
4. Paper skeleton in the CVPR template.
   - Write: introduction, related work, and the dataset section (class chart, founders per split, agreement progression).
   - Labelling wording: in Rounds 2–7, the first answer is unreviewed computer pre-labels, the second is Alissa's, and Cecilia adjudicated.
   - Replace the placeholder `README.md`.

### Phase 2: on validation only (needs Phase 1 features and `evaluate.py`)

| Who | Task |
|---|---|
| Cecilia | Zero-shot (tune the prompts); Tip-Adapter at all K values with 10 draws; EmoNet; identity normalisation with its controls; the linear probe. Ablations: text-only vs cache-only vs both, α/β sensitivity, RN50 vs ViT-B/16, support from many vs few founders. **Choose the settings and the downstream model, and write them in `EXECUTION_PLAN.md`: this is the GATE.** |
| Jan | Run the leakage check. Run face vs wide crop on validation (CLIP methods only; EmoNet stays face-only). |
| Alissa | Method section: Tip-Adapter logit, identity normalisation, macro-F1, and bootstrap as equations; the implementation-details table. |

### Phase 3: test, run once after the GATE

| Who | Task |
|---|---|
| Alissa | Run `evaluate.py` on test for every frozen method. Random and targeted test sets go in separate tables, with CIs. |
| Cecilia | K-curve plot, ablation tables, extension vs its control, linear probe vs Tip-Adapter. Freeze the downstream model for RQ2. |
| Jan | Error analysis by tag on test; face grids with correct and failed predictions; the face vs wide crop result on test. |

### Phase 4: RQ2 (needs the frozen model)

Alissa scores every founder face in the plan's window with the frozen model, aggregates the scores, and fits M0/M1/M2.
Report one exploratory table (n = 56) with no causal claims.

Caveat: for support founders, the cache contains some of their own labelled faces.
Either leave a founder's own cached faces out when scoring that founder, or state the caveat in the report.

### Phase 5: write-up and hand-in

| Who | Task |
|---|---|
| Each person | Writes the results section for their own experiments and makes the matching slides. |
| Alissa | Assembles the 6-page paper and appendix, abstract, conclusion, and the limitations and future-work section. |
| Jan | Updates `EXECUTION_PLAN.md` with final counts and results; commits the small result tables and code; opens the final PR to `main`. |
| Everyone | One sentence each in the paper explaining every change from the proposal: 40 → 56 pitches, negative class, D1, D2, K = 32/all, wide crop, the extension. Read the full paper once before submitting. |

**Bottleneck:** Cecilia's Phase 1 code changes and feature runs. Jan takes over the `--view` change if she is overloaded.

---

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
