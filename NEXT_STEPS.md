# Next Steps

What is left after Round 1 labelling, in what order, and what can run at the same time.
Background and earlier decisions: [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md) (its status section is
out of date, last updated 4 Nov) and [`LABELLING_GUIDE.md`](LABELLING_GUIDE.md).

_Written 12 Nov 2026 (branch `jan-data-prep`)._

---

## 1. Where we are

| Step | Status |
|---|---|
| 0–5. Pitches, frames, faces, founders, crops, splits, labelling tool + guide | ✅ done |
| 6a. Calibration | ✅ 5 Nov: 38% agreement, kappa 0.25 → step-by-step rules added to the guide |
| 6b. Round 1 labelling (630 crops, Jan + Cecilia) | ✅ 65% agreement, kappa 0.45 (talking 0.61, turned 0.68, occluded 0.33) |
| 6c. Round 1 disagreements settled | ✅ all 222 → `annotations/labels/adjudicated_1.csv` |
| 6d. Round 1 final labels | ✅ `annotations/expression_labels.csv` (630 crops: 408 agreed, 222 settled) |
| 6e. Class decision (D4) + later rounds | ✅ Four-class mapping chosen 16 Nov; Rounds 2–7 sampled, with Rounds 2–7 still provisional (see `RARE_SEARCH_STATUS.md`) |
| 7. CV experiments (RQ1) | ⏳ environment only (PyTorch, CLIP, EmoNet weights downloaded) |
| 8. Funding analysis (RQ2) | ⏳ not started |
| 9. Report + slides | ⏳ not started |

**Files** (`annotations/labels/`): `jan.csv`, `cecilia.csv` (one row per answer, newest row
wins; columns face_id, annotator, round, label, talking, turned, occluded), `adjudicated_1.csv`.
**Tools:** `label_tool.py` (label), `compare_labels.py` (agreement + disagreement sheet),
`adjudicate.py` (settle disagreements, `--export` writes the final file).

### Round 1 label counts

| Label | Total | Support | Validation | Test | Founders | Test founders |
|---|---|---|---|---|---|---|
| neutral | 318 | 165 | 66 | 87 | 87 | 27 |
| happy | 213 | 104 | 36 | 73 | 78 | 26 |
| surprised | 34 | 13 | 7 | 14 | 28 | 11 |
| sad | 22 | 12 | 2 | 8 | 16 | 5 |
| fear | 21 | 9 | 10 | 2 | 14 | 2 |
| angry | 12 | 9 | 1 | 2 | 7 | 2 |
| uncertain | 10 | 3 | 4 | 3 | 10 | 3 |
| *sad + fear + angry ("negative")* | *55* | *30* | *13* | *12* | — | *6* |

Plan rule (Step 6.3): drop or merge a class with **< ~60 test examples or < ~8 test founders**.
Only neutral and happy pass. This is why D4 and Round 2 come next.

---

## 2. The order at a glance

```
              ┌───────────────────────────── TODAY: decisions D4, D1, D2 ─────────────────────────────┐
              │                                                                                        │
   SEQUENTIAL │  A1 D4 classes ─► A2 pick Round 2 crops ─► A3 label Round 2 ─► A4 settle + freeze labels │
   (critical  │                                                                       │                │
    path)     │                                                                       ▼                │
              │                                         B6 final model runs (test set) ─► B7 freeze model
              │                                                                                        │
              │                                                    C4 score founders ─► C5 funding models
              │                                                                                        │
              │                                                                          D3 results, report, slides
              └────────────────────────────────────────────────────────────────────────────────────────┘

   PARALLEL (start now, must be ready before A4 finishes):
     A0  set up the Round 2 picking model (HSEmotion / py-feat)       ──► feeds A2
     A5  combined Round 1 + 2 export in adjudicate.py                 ──► needed by A4
     B1  CLIP features for all crops      B2 zero-shot CLIP + Tip-Adapter
     B3  EmoNet test run + class mapping  B4 evaluation code          B5 tuning on validation
     C1  D1 + pre-registration note       C2 business baseline M0     C3 shot → founder → pitch code
     D1  ethics / licences (D5)           D2 report: data + labelling sections
     E   housekeeping
```

**Critical path:** D4 → pick Round 2 crops → label Round 2 → settle + freeze labels → final
model runs → freeze model → score founders → funding models → results in the report.
Everything else should be finished before the labels are frozen, so the final runs can start
the same day.

---

## 3. Decisions to make first (together, ~30 min)

| # | Decision | Options | Recommendation | Blocks |
|---|---|---|---|---|
| **D4** | Expression classes | (a) neutral / happy / surprised / negative (sad+fear+angry) · (b) neutral / happy / surprised · (c) neutral / happy | **(a)**, with Round 2 aimed at surprised and negative; fall back to (b) if Round 2 finds too few negative faces. (c) turns RQ1 into smile detection. | A2, B3 mapping, B4 class list |
| **D1** | Funding predictor window | presentation + qa · presentation only | **presentation + qa** as primary (presentation-only is thin: 11/90 founders < 10 shots), presentation-only as robustness check | C1, C4 |
| **D2** | Dataset size for RQ2 | source 200–500 more pitches · keep 56 pitches, exploratory | Decide now. More pitches = more pipeline work (Steps 1–5 again, ~20 s review per pitch). With 56, say clearly in the report that RQ2 is exploratory. | C5 scope |
| D5 | Ethics / licences | — | Check university requirements; InsightFace non-commercial only, EmoNet CC BY-NC-ND 4.0 | report |

**What to do with the answer:** add a row to the decisions log in `EXECUTION_PLAN.md`; for D4 also
update `LABELLING_GUIDE.md` (the labels stay the same keys, the merge happens afterwards).
`uncertain` is never a class: those crops are left out of training and evaluation.

---

## 4. Track A — Labels (sequential, critical path)

### A0. Set up the Round 2 picking model *(parallel, start now)*
- Install a facial-expression model that is **not** one of the three we compare (CLIP,
  Tip-Adapter, EmoNet): HSEmotion (`hsemotion` / `hsemotion-onnx`) or py-feat.
- Run it once on all **16,792** founder crops (`data/crops/crops.parquet`), good quality only.
  Save per-crop class probabilities to `data/faces/round2_scores.parquet`.
- Check it on the 630 Round 1 labels: does its top class for "happy" / "surprised" / "sad" agree
  with ours more often than chance? (Just a sanity check, not a result.)
- **Done when:** probabilities exist for every crop and the sanity check looks reasonable.

### A1. Decide classes (D4) — see §3.

### A2. Pick the Round 2 crops *(needs A0 + A1)*
- Exclude the 630 Round 1 crops.
- For each rare class (e.g. surprised, negative): take the crops with the highest model
  probability, **max 2–3 per founder**, spread across support / validation / test. Add some
  crops from the `post_decision` window (allowed for CV, never for funding).
- Add ~10–15% random crops so the annotators can't assume every crop is a rare expression.
- Shuffle. Target **~300 crops**. Save as `annotations/label_round2.csv` with the same columns as
  `label_round1.csv` (order, face_id, founder_id, split, window, path).
- **Write down how they were picked** (model, thresholds, per-founder cap): this changes the
  class mix of the test set and must be in the report.
- Make the crop pack: `uv run scripts/make_label_pack.py --sample annotations/label_round2.csv`.
- **Done when:** the sample file and crop pack exist and the selection is described in
  `EXECUTION_PLAN.md`.
- New script: e.g. `scripts/sample_round2.py`.

### A3. Label Round 2 *(needs A2)*
- Jan and Cecilia, separately, same guide, no discussion of individual crops:
  ```
  uv run scripts/label_tool.py --annotator jan --sample annotations/label_round2.csv --round 2
  ```
  (Cecilia: the light `uv run --no-project --with opencv-python --with pandas ...` version.)
- ~300 crops ≈ 1–1.5 h each, in 30–40 min sessions. Both push their own file.
- **Done when:** both files have all Round 2 crops (`compare_labels.py` reports ~300 shared crops).

### A4. Compare, settle, freeze *(needs A3 + A5)*
```
uv run scripts/compare_labels.py --round 2 --annotators jan cecilia --sample annotations/label_round2.csv
uv run scripts/adjudicate.py     --round 2 --annotators jan cecilia --sample annotations/label_round2.csv
```
- Settle together (~30–45 min). Decisions go to `adjudicated_2.csv`.
- Export the **combined** Round 1 + 2 file (see A5), apply the D4 merge (keep the original
  6-class label in its own column so the merge can be undone), drop `uncertain` for modelling.
- Record Round 2 agreement / kappa and final class counts per split in `EXECUTION_PLAN.md`.
- **Freeze:** commit `annotations/expression_labels.csv` with a tag, e.g. `git tag labels-v1`.
  From here on, labels don't change.
- **Done when:** every class kept has enough test examples/founders, or D4 is revised (e.g. drop
  negative) and recorded.

### A5. Combined export *(parallel, before A4)*
- Today `adjudicate.py --export` writes only one round to `annotations/expression_labels.csv`,
  so exporting Round 2 would **overwrite Round 1**.
- Change it to build the final file from all rounds (Round 1 + Round 2), with a `round` column,
  the 6-class label, the merged class (`label_final`), and the original two answers.
- **Done when:** re-exporting Round 1 alone still gives the same 630 rows as today.

### A6. Agreed examples for the guide *(parallel, any time)*
- Fill in the guide's empty "Agreed examples" section with 30–50 crops from Round 1 where both
  agreed or the decision was clear (a few per label and tag, incl. hard cases), one line each.

---

## 5. Track B — CV experiments, RQ1 (mostly parallel, final runs after A4)

All tuning uses **validation founders only**. Do not look at test-set scores before A4 is done.

### B1. CLIP features for all crops *(start now)*
- OpenAI CLIP **RN50** (Tip-Adapter's default) and **ViT-B/16**, via `open_clip`, on MPS.
- Encode all 16,792 crops once; save to `data/features/clip_<model>.npy` + an index of face_ids.
- Run with low priority (`nice -n 10`).
- **Done when:** features exist for every crop and both models.

### B2. Zero-shot CLIP + Tip-Adapter *(start now, needs B1)*
- **Zero-shot:** text prompts per class (e.g. "a photo of a person with a {happy} facial
  expression"), several templates averaged.
- **Tip-Adapter** (re-implement on the cached features, faithful to the paper): cache keys =
  support features, values = one-hot labels; logits = zero-shot + α · exp(−β(1 − sim)) · values.
- Support sets for K = 1, 4, 8, 16 per class, **≤ 2 examples per founder per class**, drawn only
  from support founders; **several random draws** (e.g. 10 seeds) per K.
- New script: e.g. `scripts/clip_experiments.py`.

### B3. EmoNet *(start now; mapping after D4)*
- Test run of the downloaded EmoNet code (needs the team's OK to run it), 8-class weights,
  input = centre 1/1.5 of the crop (`make_crops.tight_box()`), 256 px, RGB in [0, 1].
- Map its classes to ours: neutral, happy, surprise → surprised, and sad/fear/anger → negative
  (if D4 = a). Disgust/contempt → not used (or → negative; decide and record).
- **Done when:** EmoNet predicts on all crops and the mapping is written down.

### B4. Evaluation code *(start now)*
- Macro-F1 (primary), per-class recall, confusion matrix.
- **95% CIs by founder-level bootstrap** (resample founders, not crops).
- Mean ± spread across support draws for Tip-Adapter.
- Test it on Round 1 labels with the validation split.
- New script: e.g. `scripts/evaluate.py`.

### B5. Tuning on validation *(needs B1–B4; re-run after A4)*
- Prompt templates (zero-shot), α/β (Tip-Adapter), backbone choice — on validation founders.
- Start now on Round 1 labels; repeat once the Round 2 labels are in.

### B6. Final runs on the test set *(needs A4 + B5)*
- All three methods, chosen settings, test founders only. Results table + confusion matrices.
- **Leakage demo:** same Tip-Adapter, random crop split vs person-disjoint split — shows how
  much a random split overstates accuracy.
- **Error analysis:** by tag (talking, turned, occluded), blur, face size, several founders in
  the frame.

### B7. Freeze the model *(needs B6)*
- Pick the model for Step 8 (best validation macro-F1, decided before looking at test if
  possible). Record the choice and settings in `EXECUTION_PLAN.md`. No changes after this.

---

## 6. Track C — Funding analysis, RQ2 (prep now, results after B7)

### C1. Pre-registration note *(needs D1; before any funding result)*
- Write in `EXECUTION_PLAN.md`: predictor window, outcome definitions (`Got Deal`; "≥ 1 offer"
  = deal + offer_declined), exact expression features (e.g. M1 = mean P(happy); M2 = + mean
  P(surprised), + mean P(negative)), covariates, model, CV scheme, metrics, minimum data per
  founder (e.g. ≥ 10 shots).
- **Done when:** committed **before** C4 runs.

### C2. Baseline M0 *(start now)*
- Business variables from `data/external/shark_tank_us.csv`: log ask amount, equity offered,
  team size, gender (`Pitchers Gender`, confounder of smiling). No faces needed.
- Regularised logistic regression, season-aware CV; ROC-AUC, PR-AUC, Brier with CIs.

### C3. Aggregation code *(start now)*
- Per face → **per shot** (mean) → **per founder** (mean over shots) → **per pitch** (mean over
  founders). Means/proportions only, never frame counts. Screen time as a diagnostic, not a
  predictor. Test it with dummy scores.

### C4. Score founder faces *(needs B7 + C1)*
- Frozen model on all founder faces in the chosen window(s) (presentation + qa;
  presentation-only for the robustness check). **Never** `post_decision`.

### C5. Funding models *(needs C2–C4)*
- M0 → M1 (+ smiling) → M2 (+ 1–2 pre-registered features). Report as exploratory (n = 56
  unless D2 adds pitches); no causal claims.

---

## 7. Track D — Report and slides

| Task | When |
|---|---|
| D1. Ethics + licences (D5) | now |
| D2. Data pipeline section (Steps 1–5, numbers from `EXECUTION_PLAN.md`) | now |
| D2. Labelling section: guide, calibration (38%, kappa 0.25) → Round 1 (65%, kappa 0.45), how disagreements were settled, Round 2 selection | now; add Round 2 after A4 |
| D3. Results RQ1 (B6), RQ2 (C5), limitations (perceived vs felt emotion, TV editing, small n, licences) | after B6 / C5 |
| D3. Slides; replace placeholder `README.md` and `main.py` | last |

---

## 8. Track E — Housekeeping (any time)

- [ ] `git push` (branch is ahead of GitHub); commit the timestamp-column removal.
- [ ] Update the status section and decisions log in `EXECUTION_PLAN.md` (still says 4 Nov).
- [ ] `EXECUTION_PLAN.md` still mentions "seconds per crop" / "logs time per crop" (lines ~97,
      276, 306) — remove.
- [ ] Delete `annotations/pitches.xlsx` and `annotations/pitches_annotated.csv` if not wanted.
- [ ] Commit or drop the `ipykernel` change in `pyproject.toml` / `uv.lock`.

---

## 9. Who does what (suggestion)

| Person | Now (parallel) | Then |
|---|---|---|
| **Everyone** | D4, D1, D2 decisions (§3) | — |
| **Jan** | A0 Round 2 picking model, B1 CLIP features, B2 zero-shot + Tip-Adapter | A2 pick crops → A3 label → A4 settle; B6 final runs |
| **Cecilia** | B3 EmoNet test run + mapping, A6 agreed examples, A5 combined export | A3 label Round 2 → A4 settle |
| **Alissa** | B4 evaluation code, C2 M0, C3 aggregation, C1 pre-registration, D2 report sections | C4–C5 funding models, D3 |

## 10. Rules

1. **No test-set scores before the labels are frozen (A4) and settings are chosen on validation.**
2. **No funding result before D1 and the pre-registration note (C1) are committed.**
3. **Round 2 crops are picked only after D4**, with a model that is not in the benchmark.
4. **A5 before exporting Round 2**, or Round 1 labels get overwritten.
5. Never relabel borderline faces to balance classes; `post_decision` faces are for CV only.
6. Label separately; don't discuss individual crops until both have finished a round.
