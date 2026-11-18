# What we need for top marks

How our project compares with four past projects from this course (assumed to have scored
20–21/21), and what we still need to add. Read alongside [`NEXT_STEPS.md`](NEXT_STEPS.md)
(task list) and the [revised proposal](Pitch_Affect_Funding_Revised_Proposal.md).

_Written 17 Nov 2026. Results do not exist yet; this is about what the finished paper must contain._

Past projects reviewed:

| Project | What they did |
|---|---|
| **WorldPrediction** | Replaced an MLP with a Transformer; key finding "temporal order is the key signal" (F1 0.985 vs 0.484) |
| **DAFT-Drive** | Global YOLO → routed specialist detectors; 0.6819 mAP50 at 84.6 FPS (+41.8%) |
| **SuperCLIP-Recon** | Added a caption-token reconstruction head to a SuperCLIP-style baseline; **null result** (+0.317 R-sum, CI crosses zero) |
| **Temba Panoptic** | Inserted temporal (Mamba-inspired) blocks into Mask2Former; **very low absolute scores** (PQ 3.57 → 4.58) |

---

## 1. What all four papers have in common

| Feature | WorldPrediction | DAFT-Drive | SuperCLIP-Recon | Temba Panoptic |
|---|---|---|---|---|
| Changes an existing method | ✅ | ✅ | ✅ | ✅ |
| A control: "is it just extra capacity?" | ✅ shuffled order | ✅ random/uniform routing | ✅ λ = 0 baseline | ✅ +3 decoder layers |
| Sweep of one key setting | ✅ | ✅ top-K | ✅ λ, mask rate | ✅ K = 1, 2, 3 blocks |
| Architecture / pipeline figure | ✅ | ✅ | ❌ | ✅ |
| Method written as equations | — | — | ✅ | ✅ |
| Implementation-details table | — | — | ✅ | ✅ (as text) |
| Visual examples of model outputs | ✅ | ✅ | ❌ | ✅ |
| Repeated runs / confidence intervals | ❌ | ❌ | ✅ 5 seeds + CI | ❌ |
| Limitations + future work section | ✅ | ✅ | ✅ | ✅ |
| Public code link | ✅ | ✅ | ✅ | ✅ |

### What this tells us about how top marks are given

1. **Every paper changed the base method.** None of them only applied a paper as published. Our
   proposal is Option A (apply Tip-Adapter) and calls any modification optional. **This is our
   biggest gap.**
2. **Good results are not required.** SuperCLIP-Recon's gain is not statistically clear, and Temba's
   scores are very low (half the dataset, 3 test videos). The marks come from a clear idea, a fair
   control, and an honest reading of the results.
3. **Every paper has a control** that rules out "it only helped because we added something".
4. **On rigour, our plan is already stronger than all four:** founder-level bootstrap CIs,
   10 support draws per K, person-disjoint splits, a preregistered funding analysis.
5. **None has a second research question.** RQ2 is extra for us; keep it short.

---

## 2. Our proposal against that pattern

| Feature | Our project | What to do |
|---|---|---|
| Changes the method | ⚠️ "optional Option B-style" extension | **Make it the core contribution** (§3A) |
| Capacity control | ❌ not planned | **Add** (§3A, §3B) |
| Setting sweep | ✅ K = 1, 4, 8, 16 (+ 32 and all, added 18 Nov); α/β grid | — |
| Comparison methods | ✅ zero-shot CLIP, EmoNet | — |
| Pipeline / method figure | ❌ | Add |
| Equations | ❌ | Tip-Adapter logit, our extension, macro-F1, bootstrap |
| Implementation table | ❌ | Add |
| Visual examples | ❌ | Face grid with each model's prediction |
| CIs / repeated runs | ✅ better than all four | — |
| Leakage demonstration (H1c) | ✅ planned, no script yet | Build |
| Error analysis | ✅ planned; talking / turned / occluded tags already labelled | Build |
| Own labelled dataset | ✅ **none of the four built one** | Show it off: class chart, κ, pipeline figure |
| Limitations | ✅ planned | — |
| Code link + README | ❌ README is a placeholder | Fix |

---

## 3. What to add

### A. One method extension as the core contribution (most important)

Our proposal is built around one worry: that the model learns *who* the founder is instead of
their *expression*. The extension should tackle that directly.

**Identity-normalised Tip-Adapter (recommended).** Before classifying a face, subtract that
founder's average CLIP feature, so the model sees how this face differs from the person's usual
face.

- **Allowed at test time:** we already know which faces belong to the same founder (face
  clustering); no expression labels are used.
- **Cheap:** a few lines on the cached CLIP features from `scripts/clip_features.py`; no training.
- **Fits the story:** the leakage demonstration shows the problem, the extension tries to fix it.

**Its control** (our version of Temba's "+3 decoder layers"): subtract a *random other founder's*
average, or the global average. If only the founder's own average helps, the gain comes from
removing identity, not from re-centring the features.

**Optional second extension:** smooth predictions over time within one camera shot (already a
stretch goal in the proposal; matches the video angle of Temba).

### B. A control for Tip-Adapter itself

A **linear probe** (logistic regression) trained on the same K support faces. Answers: does
Tip-Adapter's cache beat simply training a classifier on the same examples?

### C. Paper contents

1. **Pipeline figure:** episode → frames → faces → founders → crops → labels → 3 models
   (+ extension) → funding.
2. **Method section with equations:** Tip-Adapter logit, identity normalisation, macro-F1,
   founder-level bootstrap.
3. **Implementation table:** backbones (RN50, ViT-B/16), K, α/β grid, number of draws, crop size,
   splits.
4. **Dataset section:** class-distribution chart; labelling process (calibration 38% / κ 0.25 →
   Round 1 65% / κ 0.45 → Rounds 2–7 54% / κ 0.32); founders per split.
5. **RQ1 results:** main table with CIs (Round 1 random test and targeted test reported
   separately); K curve; leakage demonstration; extension vs its control; linear probe.
6. **Visual examples:** 8–10 faces with true label and each model's prediction, including failures.
7. **Error analysis:** results by talking / turned / occluded; confusion matrix.
8. **RQ2:** one table (M0 / M1 / M2), clearly labelled exploratory (n = 56 pitches).
9. **Limitations + future work** (see §5).
10. **GitHub link** with a real README (code and label manifests only; no frames or crops, for
    copyright reasons).

### D. Page budget (6 pages + appendix, like the examples)

| Section | Pages |
|---|---|
| Abstract + introduction (with numbers) | 0.75 |
| Related work: few-shot CLIP, FER, pitch affect, identity leakage | 0.5 |
| Dataset + labelling | 1 |
| Method: Tip-Adapter + identity normalisation + evaluation | 1 |
| RQ1 results, ablations, error analysis | 1.75 |
| RQ2 (exploratory) | 0.5 |
| Limitations + conclusion | 0.5 |
| **Appendix:** labelling guide summary, extra tables, example grids | unlimited |

---

## 4. Full list of ablations and controls

| Experiment | Question it answers |
|---|---|
| Zero-shot CLIP vs Tip-Adapter vs EmoNet | Main comparison (H1a, H1d) |
| K = 1, 4, 8, 16, 32 (10 draws each) + all 748 support faces | How many labelled faces are needed, and does more data keep helping (H1b) |
| Face crop vs wide head-and-shoulders crop (CLIP methods) | Does visual context help (H1e, added 18 Nov) |
| Random frame split vs person-disjoint split | How much leakage inflates accuracy (H1c) |
| Text only vs cache only vs both | Which part of Tip-Adapter does the work |
| α/β sensitivity | Is the result fragile to settings? |
| RN50 vs ViT-B/16 | Backbone choice |
| Support from many vs few founders | Is the cache learning identity? |
| **Identity normalisation vs random-founder / global control** | **Our extension** |
| Linear probe on the same K faces | Is the cache better than a plain classifier? |
| Round 1 random test vs targeted test | Effect of model-selected test faces |
| By tag: talking / turned / occluded | Where models fail |

---

## 5. Things that could cost marks even with good results

- **Labelling description.** For Rounds 2–7, the first answer is the computer's pre-labels, which
  no person reviewed (Jan's rows are identical to `prelabels_*.csv`). The second is Alissa;
  Cecilia adjudicated. Say exactly that; do not call it "two independent annotators".
- **Targeted test set.** Most rare-expression test faces were found by a model, so the class mix is
  not natural. Always report the Round 1 random test set alongside.
- **Modest agreement.** κ 0.32–0.45; discuss it, don't hide it.
- **RQ2 overreach.** n = 56; one table, exploratory, no causal claims.
- **Unexplained changes from the proposal.** One sentence each: 40 → 56 pitches; angry →
  negative (angry + sad + fear); 200–500 → 56 pitches (D2); presentation → presentation + Q&A (D1);
  K extended to 32/all; face vs wide-crop comparison added.

---

## 6. Who does what (suggestion)

| Who | Tasks |
|---|---|
| **Alissa** | Freeze labels; evaluation script (B4); RQ2 (C1–C5); paper skeleton + dataset section; README |
| **Cecilia** | Re-run CLIP / Tip-Adapter / EmoNet on frozen labels; ablations; identity normalisation + its control; linear probe |
| **Jan** | Leakage demonstration; error analysis + face grids; founder-identification error rate; `shark_tank_us.csv` |
| **Everyone (30 min)** | Decide D1, D2, D5; agree the extension; agree the labelling wording |

## 7. Order of work

_Update 18 Nov: step 1 is done (tag `labels-v1`). The full phased plan and split now live in [`NEXT_STEPS.md`](NEXT_STEPS.md)._

1. Freeze the labels (fix `alissa.csv` round values, move `adjudicated_2–7.csv` into
   `annotations/labels/`, run `adjudicate.py --export-all`, rebuild `annotations/four_class/`,
   tag `labels-v1`).
2. Evaluation script (B4).
3. Team agrees on the method extension.
4. Re-run models on frozen labels; add extension, its control, and the linear probe.
5. Paper skeleton in the CVPR template; dataset section first.
