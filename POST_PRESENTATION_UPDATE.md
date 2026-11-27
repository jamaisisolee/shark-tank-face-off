# Update after the presentation (24–27 Nov 2026)

What was added after the 24 Nov talk, what it shows, and what still has to go into the **poster (1 Dec)** and the **paper**. This work was developed on `alissa/phase4-extension` and merged into `main`. Each result has a script, a table in `results/tables/` and, where useful, a figure in `results/figures/`; `results/README.md` maps every file to a paper section.

**Ground rules followed throughout:**
- the test set was scored once for Phase 4, after its settings were frozen and pushed (commit `f0b5025`);
- all other new analyses use support and validation only, or re-read frozen predictions;
- every new claim was written into `EXECUTION_PLAN.md` before it was run.

---

## 1. What was done

| Step | What it is | Output |
|---|---|---|
| **B2.3** results folder | Committed results folder for the course code checklist: tables and PNGs only (no crops, no PDFs). Rebuilt by `scripts/export_results.py` | `results/`, `results/README.md` |
| **B2.4** confusion matrices | Zero-shot CLIP vs EmoNet vs the combined model, both test sets | `figures/confusion_test_{random,targeted}.png` |
| **B2.5** identity diagnostic | How much of CLIP's face features is identity vs expression (support + validation) | `tables/identity_diagnostic.*` |
| **Phase 4** extension (post-GATE, pre-registered) | Three fixes, each with matched controls, selected on validation, tested once:<br>(a) **B2.14** remove the "identity directions" learned from unlabelled faces of the support founders;<br>(b) **B2.15** rescale Tip-Adapter's memory votes (`zsoftmax`);<br>(c) **B2.12** smooth predictions over the same founder within a camera shot / ±1–4 s | `tables/phase4/`, `figures/phase4_k_sweep.png` |
| **B2.8** paired significance | Founder normalisation vs raw, same K, paired founder bootstrap (re-scoring of frozen test predictions) | `tables/phase4/test/metrics.csv` |
| **B2.6** feature map | 2D PCA of support faces: raw / founder mean removed / identity directions removed, coloured by founder and by expression | `figures/feature_map.png`, `tables/feature_map.*` |
| **B2.9** human vs model | Is the model as good as a second annotator? Round 1 faces, κ with one annotator | `figures/human_vs_model.png`, `tables/human_vs_model.*` |
| **B2.7** leakage × normalisation | Does identity normalisation reduce the random-split inflation? | `figures/leakage_norm.png`, `tables/leakage_norm.*` |

Nothing needed a GPU or HPC: everything runs on the saved CLIP features and prediction files.

---

## 2. Main findings

### Thesis: CLIP encodes *who* a face is before *what expression* it shows

**Diagnosis (B2.5, B2.6)**, on support + validation faces:
- **Founder explains 65% of the feature variance, expression 2%.** By chance, founder would explain 5% and expression 0.2%.
- **A face's nearest other face is the same person 99% of the time**, and never from the same camera shot, so this is identity, not duplicate frames.
- **The memory's 1-nearest-neighbour vote is right 44% of the time, below always saying "neutral" (62%).** This explains why validation switched Tip-Adapter's memory off (α = 0.01).
- **The founder mean is the only GATE variant that removes identity:** founder variance 65% → 7%, same-person neighbours 99% → 51%, with expression kept. Its controls leave identity at 65–78%.
- **The feature map shows it directly:** raw features form one tight cloud per person, and after removing identity the people mix. Expression does not become more visible, though: same-expression neighbours stay at 58% and expression explains 2–3% in every version.

**Leakage (B2.7):** the founder mean removes most of it.

| Linear probe: inflation from a random split | none | founder mean | global (control) | random founder (control) | founder − none [95% CI] |
|---|---|---|---|---|---|
| K = 16 | +4.1 | **−1.8** | +4.9 | +4.6 | −5.9 [−9.5, −2.4] |
| K = all | +8.9 | **+2.7** | +9.1 | +8.0 | −6.3 [−8.5, −4.0] |

This was the pre-registered prediction, and it holds at both K. The controls do not reduce inflation, so the effect comes from removing that person's own identity. One finding links the two results: a random split helps because CLIP recognises the person, and removing the person removes most of that help.

**Founder normalisation on test (B2.8):**
- **It significantly helps the few-shot probe:** K = 16, targeted test, 0.442 vs 0.377, **Δ +6.5 [+2.8, +9.5]**. On the random test: +3.9 [−0.2, +8.5].
- **The headline "0.630 vs 0.605"** (probe + zero-shot, K = all, targeted) is **+2.5 [−1.8, +6.5], not significant.** Random test: +1.0 [−5.5, +8.2].
- At K = all the probe alone goes the wrong way on the random test (−8.4 [−19.5, +0.7]).

**Phase 4 fixes: an informative null.** All pre-registered claims fail on test:

| Claim (at the validation-selected setting) | Random test | Targeted test |
|---|---|---|
| Probe, identity directions removed (k = 44) vs raw, K = all | 0.379 vs 0.580 | 0.410 vs 0.531 |
| Probe + zero-shot, k = 8 vs raw | 0.585 vs 0.605 | 0.586 vs 0.605 |
| Tip-Adapter, k = 8 + `zsoftmax` vs raw | 0.559 vs 0.536, but PCA / random directions are higher | 0.577 vs 0.578 |
| "The memory works" (≥ 5% of predictions changed and beats zero-shot) | 4.8% changed, 0.559 < 0.562 | 5.5% changed, 0.577 < 0.589 |
| Zero-shot with projected text (secondary) | +2.0 [−2.5, +7.4], PCA higher | +0.5 |
| Smoothing, combined model (±1 s) | −2.6 [−8.8, +1.6] | +0.2 [−1.5, +1.5] |
| Smoothing, zero-shot (same shot) | +1.2 [−1.9, +4.0] | +0.3 |

- **The validation gains (+1 to +4 points) were selection noise.** The matched controls and the single test run were designed to catch exactly this.
- **The memory rescaling (B2.15) fixes the vote's scale but not its content:** the memory now changes 3–10% of predictions, but it fixes about as many faces as it breaks.
- **A likely reason identity directions don't transfer:** on the 45 support founders they bring founder variance down to 7%, but with new (validation) founders included it is still 30%. The directions are specific to the people they were learned from.

**Human yardstick (B2.9).** On Round 1 faces of the random test (163 faces, 27 founders; faces either annotator called "uncertain" are dropped):

| | κ with one annotator [95% CI] | Δ vs human–human |
|---|---|---|
| Human vs human (Jan vs Cecilia) | 0.53 [0.44, 0.62] | — |
| Zero-shot CLIP | 0.36 [0.24, 0.47] | −0.17 [−0.29, −0.06] |
| EmoNet | 0.39 [0.30, 0.48] | −0.14 [−0.26, −0.02] |
| **Combined model** | **0.58** [0.49, 0.66] | +0.05 [−0.05, +0.15] |

- **The combined model agrees with one annotator about as well as the two annotators agree with each other.** Zero-shot CLIP and EmoNet are clearly below that level.
- **Model errors fall on the faces humans find hard:** the combined model is right on 85% of faces the humans agreed on, 52% of those they disagreed on.
- **The humans disagree mainly about where "neutral" ends:** one annotator labels almost no faces surprised or negative (0–1%), the other 9% each.
- Validation shows the same pattern.

---

## 3. Corrections the paper needs (found while checking)

| # | Where | Fix |
|---|---|---|
| C1 | `sec/5_experiments.tex` §Identity leakage; `sec/1_intro.tex` contributions | The Tip-Adapter leakage rows were made on 19 Nov with the **original prompts**, before the prompt recipe was frozen. With the frozen prompts: K = 16 **−0.1 ± 3.9** (0.520 → 0.520), K = all **+6.5 ± 2.6** (0.337 → 0.402), instead of +0.2 and +8.1 (0.310 → 0.391). Intro: "up to 8.1 points for Tip-Adapter" → **6.5**. Probe numbers are unchanged (reproduced exactly). Source: `results/tables/leakage/` |
| C2 | `sec/1_intro.tex` line ~48: "founder normalisation improves over raw and controls (0.630 vs 0.605)" | Not significant: Δ +2.5 [−1.8, +6.5]. Suggest instead: founder normalisation significantly helps the few-shot probe (K = 16 targeted +6.5 [+2.8, +9.5]); at K = all, 0.630 vs 0.605 has a CI that includes 0. (The +4.1 [+1.4, +6.5] in §5 is vs zero-shot, which is correct.) |
| C3 | GATE table in `EXECUTION_PLAN.md`; any place quoting the combined model's validation score | 0.627 belongs to a later run (19 Nov 14:13). The scored predictions (13:26, also used for RQ2) give **0.623**. Cecilia: do the two runs differ in settings? |
| C4 | `sec/3_dataset.tex` / §Limitations | κ = 0.45 is six-class over all 630 Round 1 faces (reproduced). The four-class κ on the random-test faces is 0.53, which is the yardstick used in B2.9. Say which one is meant. |

---

## 4. Next steps: poster (1 Dec)

**Story:** Diagnose → Fix → Prove, built on the thesis above. Suggested panels and figures (all in `results/figures/`):

| Panel | Content | Figure / number |
|---|---|---|
| 1. Data and task | 56 pitches, four classes, person-disjoint split | (existing slides) |
| 2. **Diagnose** | "Identity explains 65% of what CLIP sees; expression 2%." Same-person neighbours 99% | `feature_map.png` (top row and founder-mean row) |
| 3. **Consequence** | The memory votes worse than "always neutral" (44% vs 62%), so validation switches it off; a random split inflates scores by up to 8.9 points | `k_curve.png`, leakage numbers |
| 4. **Fix and prove** | The founder mean removes leakage (+8.9 → +2.7; controls don't) and helps the few-shot probe (+6.5 [+2.8, +9.5]); learned identity directions and memory rescaling don't beat matched controls on test (honest null) | `leakage_norm.png`, `identity_norm.png`, one line from the Phase 4 table |
| 5. **Practical answer** | The combined model is on par with a second annotator (κ 0.58 vs 0.53); zero-shot and EmoNet are below | `human_vs_model.png`, `confusion_test_targeted.png` |
| 6. RQ2 | 2–3 lines: no reliable gain over business variables (n = 56) | — |

**To do for the poster:**
- [ ] Choose 4–5 figures from the list above, export at poster size from `figures/*.pdf` (local, not on GitHub).
- [ ] Use letters for founders (as in `feature_map.png`); no face crops until D5 (licence) is decided.
- [ ] Decide whether the annotators appear by name or as "Annotator A / B" (`human_vs_model.png`).
- [ ] One line of method per panel; put CIs on every number we compare.

---

## 5. Next steps: paper

**Sections and suggested owners** (from the owner notes in `paper/sec/*.tex`):

| Section | To do | Source |
|---|---|---|
| Abstract (`0_abstract`) | Fill the extension `\TODO`: founder mean removes leakage and helps the few-shot probe; the Phase 4 fixes are a null vs controls. Add the human yardstick sentence | §2 above |
| Intro (`1_intro`), Alissa | Apply C1 and C2; make the thesis the first contribution. Title idea: *"Who, Not What: Identity Shortcuts in Few-Shot CLIP Expression Recognition"* (team decision) | — |
| Method (`4_method`) | Short paragraph on the identity diagnostic (η², nearest neighbour); Phase 4 methods in 3–4 sentences, marked post-GATE | `scripts/identity_diagnostic.py`, `EXECUTION_PLAN.md` §Phase 4 |
| §5 Identity normalisation, Cecilia | Fill the `\TODO` table (none / founder / random / global) and add the B2.8 paired Δ | `tables/identity_norm.*`, `tables/phase4/test/metrics.csv` |
| §5 Number of shots, Cecilia | K-curve figure and paragraph (`\TODO`) | `figures/k_curve.png` |
| §5 Identity leakage, Jan | Apply C1; add the normalisation rows and the one-sentence link to identity | `tables/leakage_norm.md`, `figures/leakage_norm.png` |
| §5 new: Diagnosis | 65% vs 2%, nearest neighbour 99%, vote < "always neutral"; feature map figure | `tables/identity_diagnostic.tex`, `figures/feature_map.png` |
| §5 new: Post-GATE extension | Phase 4 null with controls; 1 table + 2–3 sentences, clearly labelled post-GATE | `tables/phase4/test/summary.md` |
| §5 Evaluation | Human vs model paragraph (κ yardstick, agreed vs disagreed faces) | `tables/human_vs_model.md` |
| §5 Error analysis, Jan | Add the confusion figure | `figures/confusion_test_targeted.png` |
| Limitations (`7_conclusion`) | Remove "temporal smoothing" from future work (it was tested: no gain); add that the identity directions are specific to the support people; mention annotator threshold differences | §2 above |
| Related work | One paragraph "identity in expression recognition" (check each bib entry): De-expression Residue Learning (CVPR 2018), Identity-Aware CNN (FG 2017), Null It Out / INLP (ACL 2020) | — |
| Appendix | RN50, calibration, ViT-L/14, refit, full wide-crop table, RQ2 table; full identity-diagnostic and leakage tables | `results/tables/` |

---

## 6. Still open

- [ ] **Cecilia:** settings of the 13:26 vs 14:13 combined-model runs (C3).
- [ ] **Team:** D5 (whether any face crop can be shown); the title.
- [ ] **PR:** merge `alissa/phase4-extension` into `main`.
- [ ] **Optional, if time before the deadline** (deep dive): B2.10 calibration of the combined model (RQ2 averages its probabilities); B2.11 per-founder breakdown; RQ2 validity checks (EmoNet comparison, smile vs human labels), each pre-registered first.
