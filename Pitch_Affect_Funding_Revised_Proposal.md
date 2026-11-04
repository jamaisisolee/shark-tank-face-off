---
title: "Pitch Affect and Funding: Few-Shot Facial Expression Recognition Using Tip-Adapter"
subtitle: "Revised computer vision project proposal: benchmark, domain adaptation, and exploratory funding-outcome prediction"
date: "30 October 2026"
status: "Proposed study design; results and dataset sizes are targets, not completed findings"
---

# Pitch Affect and Funding
## Few-Shot Facial Expression Recognition Using Tip-Adapter

### Executive summary

This project applies **Tip-Adapter (Zhang et al., ECCV 2022)**, a few-shot CLIP adaptation method listed as **Paper #21** in the course's Computer Vision Projects list, to a new image-classification setting: **recognising displayed facial expressions of entrepreneurs in *Shark Tank US* pitch videos**. It benchmarks Tip-Adapter against **zero-shot CLIP** and a **specialised facial-expression recognition (FER) model**, with **EmoNet** as the initial candidate. The main contribution is a rigorous evaluation of whether a small set of in-domain annotations improves recognition on **previously unseen entrepreneurs**, not a claim that facial expressions determine true emotions.

A second, connected experiment asks whether facial-expression measurements provide any **out-of-sample predictive value for on-air investment outcomes beyond smiling alone**. The project uses a **two-stage data strategy**: manually annotate face crops from an initial **~40 pitches** for CV development and evaluation; then, if the automated pipeline is reliable and more episodes are available, process **200+ pitches**, ideally **300–500**, to create a larger *pitch-level* funding dataset without manually relabelling every frame. Funding prediction with only 40 pitches will be reported as exploratory, not as a conclusive predictive result.

**Course pathway:** **Option A — apply an existing paper/method to a new problem.** Applying Tip-Adapter to this new domain and systematically evaluating it is the core course deliverable. The optional temporal extension or face-specific feature adaptation could form an Option B-style method improvement, but neither is necessary to make the initial project coherent.

### What changed from the 18 October 2026 proposal?

| Aspect | Original proposal | Revised proposal | Reason |
|---|---|---|---|
| Central contribution | Broad measurement of pitch affect across modalities, plus funding inference | **Few-shot facial-expression recognition** using Tip-Adapter, measured on unseen entrepreneurs | Clearer computer vision contribution |
| Course paper | Tip-Adapter | **Tip-Adapter (#21, ECCV 2022)** | Retain the approved-list anchor |
| Comparators | Many CLIP variants, face encoders, and other methods | **Zero-shot CLIP + Tip-Adapter + one specialist FER model (EmoNet candidate)** | More informative, manageable benchmark |
| Emotion labels | Seven expressions, confidence, nervousness, enthusiasm, valence/arousal | **Pilot 3–4 observable expression classes** plus `uncertain`; add classes only if reliable | Avoid fragile subjective labels and sparse classes |
| Modalities | Face, voice, body, text, investor affect | **Founder faces only**; limited business metadata for downstream controls | Avoid sprawling multimodal engineering |
| Video sample | ~1,000 pitches envisaged | **~40-pitch CV pilot; 200+ pitch funding expansion if feasible** | Separate annotation effort from statistical sample size |
| Manual annotations | ~2,000 crops with multiple labels and three raters; 150 rated clips | **~1,200–2,000 expression-labelled face crops** as a starting budget; double-label a subset | Feasible pilot; keep annotation quality measurable |
| Outcome models | Multiple funding/terms models, text/voice controls, mediation and subgroup tests | **Simple smile-only vs multi-expression comparison**, with a small number of pre-pitch business covariates when available | Avoid overfitting and causal overclaiming |
| Video timing | Pitch, Q&A, negotiations, investor dynamics | **Founder-only frames from a prespecified pre-decision interval**, preferably opening presentation | Avoid outcome leakage and reactions to offers |
| Temporal analysis | Several temporal models and emotion dynamics | **Optional** time-series summary or smoothing experiment | Reserve for after the baseline works |

## 1. Motivation and prior work

Prior research has linked pitch delivery to investment decisions. **Stefanidis et al. (2025)** analysed smiling in *Shark Tank* and related it to funding; **Hu and Ma (2025)** studied video-based investor persuasion; **Warnick et al. (2021)** investigated happiness, anger, fear and sadness in funding pitches; and **Jiang, Yin and Liu (2019)** studied the strength, timing and duration of displayed joy. Therefore, the claim **“facial expressions in pitches predict funding” is not itself new**.

The new question here is methodological: can **Tip-Adapter**, developed for general few-shot image classification rather than facial-expression recognition in edited television footage, be adapted with a small number of labels to produce **reliable, transferable measurements**? *Shark Tank* introduces camera cuts, moving speakers, unequal face visibility, changing pose and lighting, and many repeated frames of the same people. A cache-based image classifier may accidentally learn **face identity or studio appearance** instead of expression. An evaluation designed to detect this failure mode is a meaningful computer vision contribution.

The investment application motivates the measurement task: **does a richer, better-validated visual representation add information beyond a single smile average?** Existing business research means the project should make **incremental predictive-value** claims, not claim a new emotion–funding relationship or a causal effect of expressions on investor decisions.

**Measurement caveat:** The system recognises **visible or perceived facial-expression patterns**, not a person's verified internal emotions, confidence, nervousness, sincerity, or competence. We will not use it to rank the quality of entrepreneurs or companies.

## 2. Research questions and hypotheses

### RQ1 — Primary computer vision research question

**Can Tip-Adapter improve few-shot facial-expression recognition on unseen *Shark Tank* entrepreneurs compared with zero-shot CLIP, and how does it compare with a specialised FER model?**

- **H1a (to test):** Tip-Adapter with in-domain examples improves macro-F1 over zero-shot CLIP.
- **H1b (to test):** Recognition performance changes with the few-shot support size (*K* = 1, 4, 8, 16 labelled examples per class).
- **H1c (to test):** Evaluation with the same people in training and test overestimates generalisation relative to a **person-disjoint** split.
- **H1d (exploratory):** A specialist FER model such as EmoNet may perform differently from general-purpose CLIP adaptation; the direction of the difference is unknown.

**Primary result:** Held-out-person **macro-F1**, plus per-class recall and confusion matrix, with uncertainty across suitable repeated splits or bootstrap clusters.

### RQ2 — Secondary, real-world application

**Do facial-expression features derived from the validated CV methods improve the out-of-sample prediction of on-air investment outcomes beyond mean smiling and available pre-pitch business information?**

- Compare **business-only**, **business + smiling**, and **business + a small prespecified set of expression features**.
- Repeat the expression feature comparison using the specialist FER model when outputs are sufficiently comparable.
- Analyse **offers received** when reliably labelled; otherwise use **on-air deal accepted (`Got Deal`)**, clearly acknowledging that an accepted deal combines investor and founder decisions.
- Treat the study as exploratory until a sufficiently large independent pitch sample is available. No presumption that adding expressions must improve prediction.

## 3. The required course paper and model selection

### 3.1 Tip-Adapter (mandatory project method)

**Zhang et al., “Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification,” ECCV 2022.** The method constructs a feature cache using embeddings from a small labelled support set, then combines cache-based class evidence with CLIP's zero-shot text–image similarity. This lets the project investigate how many labelled founder faces are needed to adapt a general visual representation to fine-grained expressions.

- Official code: <https://github.com/gaopengcuhk/Tip-Adapter>
- Paper: <https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/154_ECCV_2022_paper.php>

**Implementation focus:** keep CLIP and Tip-Adapter's core method comparable; tune cache parameters only on a person-disjoint validation partition. Do not select hyperparameters using the final test people. Build each expression's support examples from **multiple different founders**, not just neighbouring frames of one face.

### 3.2 Essential comparison models

| Method | Role | What we learn |
|---|---|---|
| **Zero-shot CLIP** | Baseline | How well generic visual-language prompts work without in-domain adaptation |
| **Tip-Adapter** | Main method from the course list | Whether a small labelled cache improves recognition and how performance changes with *K* |
| **EmoNet** (or another accessible specialist FER model) | Domain-specific baseline | Whether adapting a general classifier is competitive with an existing facial-expression model |

**EmoNet** implementation: <https://github.com/face-analysis/emonet>. Its categorical outputs, valence and arousal may differ from the final annotation scheme; for fair comparison, benchmark only **shared, well-defined classes** or explicitly document mapping/exclusions. Check model weights, code licence and environment compatibility before committing. If it cannot be used, substitute a documented specialist FER model rather than dropping this benchmark.

**Optional fourth model:** **DFER-CLIP** (<https://github.com/zengqunzhao/DFER-CLIP>) provides a more directly video-oriented FER comparison, but requires a separate temporal input and evaluation protocol. It is a stretch goal, not core scope.

## 4. Dataset design: separate CV evaluation from funding prediction

### 4.1 Dataset A — Annotated facial-expression dataset

**Target:** Start with approximately **10 episodes / 40 pitches** and sample frames at about **1 frame per second**. A ten-minute pitch contains about **600 sampled frames**, so **40 pitches would yield approximately 24,000 source frames** before removing non-founder views and low-quality faces. A source frame is not necessarily an entrepreneur-face image; founders are often off-screen and some frames show multiple people.

- Automatically detect faces with an existing detector (e.g. RetinaFace or MTCNN).
- **Identify founders separately**: face detection alone does not distinguish entrepreneurs from Sharks. Use founder reference images, face tracking/identity matching and spot-checks.
- Preserve `episode_id`, `pitch_id`, `founder_id`, timestamp, face bounding box, detector confidence, crop path and inclusion/exclusion status.
- Select an initial **1,200–2,000 usable, diverse founder-face crops** for human annotation (an effort budget, **not a validated minimum sample size**).
- Distribute examples across founders, pitch phases, expression candidates, lighting and camera viewpoints rather than selecting consecutive near-duplicates.
- Double-annotate a stratified subset (e.g. 200 crops), adjudicate disagreements and report inter-rater agreement.
- Pilot a small number of classes first. Suggested initial visual categories: **neutral, happy/smiling, surprised and angry**, plus an **uncertain/unreadable** exclusion label. Retain a class only if examples and annotation agreement are sufficient. Never relabel low-confidence genuine expressions simply to balance classes.

**Splitting:** Training/support, validation and final testing must be **person-disjoint**. Where feasible, block by pitch or episode as an additional robustness test. Random frame splits will only be shown, if at all, as a *leakage demonstration*, not as the headline metric. Record the number of distinct people and class counts in each split.

### 4.2 Dataset B — Pitch-level funding prediction dataset

**Target:** Extend the automated, validated CV pipeline to **200+ independent pitches**, ideally **300–500 if footage, time and verification allow**. These are **planning targets, not power-analysis results or minimum statistical guarantees**. A larger number may be necessary for stable evaluation, depending on event balance and the number of predictors.

- **No full manual facial-expression annotation for every additional pitch.** Apply the selected trained/adapted model to automatically detected, identity-verified founder faces.
- Retain a smaller **quality-control audit** of new pitches across episodes/seasons to detect drift and founder/shark identification errors.
- Match each pitch to a row in the available *Shark Tank US* outcome dataset using season, episode and startup name, checking mismatches manually.
- Candidate source: <https://github.com/satya-thirumani/shark-tank-us> (includes `Got Deal` and other pitch-level fields; verify definitions and completeness for the chosen episodes).
- Consider the original study's shared materials as supplementary sources for matching or baselines: <https://osf.io/q3vms/?view_only=8fb826c0e3eb46eea9389f0233e31545>. **Do not assume** individual smile scores or all desired outcome variables are in the released files until inspected.
- Evaluate at **one row per pitch**. Thousands of frames from a single pitch **do not** constitute thousands of independent funding labels.

**Feasibility gate:** Before promising the 200–500 pitch extension, measure the person-identification error and staff time required to process ten *additional* pitches. If reliable scaling is infeasible, retain RQ2 as a clearly identified **40-pitch exploratory analysis** and make RQ1 the evaluated result.

## 5. Processing and annotation workflow

1. **Index and segment episodes.** Store available MKV files and manually record pitch boundaries and a conservative **pre-decision presentation interval**; avoid footage after an offer or investor rejection for outcome prediction.
2. **Sample frames.** Use `ffmpeg` at approximately 1 fps, preserving true timestamps and pitch identifiers.
3. **Detect and associate founder faces.** Use pretrained face detection, tracking/identity references and human spot-checks. Exclude Sharks, audience, hosts and uncertain identities.
4. **Annotate Dataset A.** Label a diverse sample with the agreed visible-expression scheme; monitor label balance and rater agreement.
5. **Compute embeddings and baselines.** Run CLIP zero-shot prompts, Tip-Adapter caches and the specialist FER comparator.
6. **Evaluate and select the CV system.** Test on held-out founders; inspect confusion matrices, identity leakage, speaking-frame errors and image quality. Freeze model selection before downstream funding tests.
7. **Generate pitch-level features.** For all reliably processed pitches, score the founder frames in the **same prespecified observation window** and aggregate per founder, then per team/pitch.
8. **Match outcomes and test RQ2.** Compare small, prespecified prediction models at pitch level, reporting uncertainty and data limitations.

**Reproducibility:** Use Python with `uv` for dependency management; maintain deterministic splits, environment lockfiles, annotation guidelines and non-copyrighted derived manifests. FFmpeg remains a system-level prerequisite.

## 6. Computer vision experimental protocol (main assessed work)

### Experiment 1 — Few-shot adaptation

- Evaluate **zero-shot CLIP** and **Tip-Adapter at K = 1, 4, 8, 16** shots per class.
- Sample support examples from different founders; repeat support-set draws where possible.
- Choose prompting and cache hyperparameters using **validation people only**.
- Evaluate final held-out people once the protocol is fixed.
- **Metrics:** macro-F1 (primary), per-class recall, confusion matrix, and variability across eligible splits/support draws.

### Experiment 2 — Specialist FER comparison

- Evaluate **EmoNet or an alternative specialist FER model** on the same held-out face crops and aligned label categories.
- Report not only overall scores but which expression classes, poses and speaking conditions are difficult.
- If specialist outputs cannot be mapped consistently to human categories, report a smaller common-label benchmark rather than an unfair comparison.

### Experiment 3 — Identity and video robustness

- Compare **person-disjoint evaluation** with a deliberately non-independent frame split as a diagnostic for leakage.
- Investigate errors associated with talking mouths, blur, pose, camera cuts, occlusion and multiple founders.
- Optional extension: short-window temporal aggregation or smoothing of frame predictions; evaluate if it improves actual held-out recognition, not merely visual stability.

**Success criterion:** The study yields a reproducible, properly held-out comparison that establishes whether few-shot adaptation helps (or fails to help). **A negative result is valid** if the protocol is sound and limitations are transparent.

## 7. Funding-outcome study (secondary application)

### 7.1 Outcome and observation window

**Preferred outcome:** *At least one investor makes an offer*, **if** that label can be extracted and reliably checked. **Practical fallback:** GitHub `Got Deal` / on-air accepted agreement. These are not identical, and accepted TV deals may not close after the programme.

**Predictor window:** Use only **founder faces before decisions are announced**, preferably the initial entrepreneur presentation before Q&A. This reduces reverse causality and contamination from reactions to offers or rejection. Episode editing still introduces selection bias, even with this restriction.

### 7.2 Features and benchmark models

Aggregate expression measures **first per person, then per pitch**, to avoid overweighting founders who receive more close-ups. Predefine only a small number of usable variables; candidates include mean smiling/happiness, proportion neutral and one composite of other expressions. Avoid estimating many separate rare-expression predictors with a small number of pitches.

| Funding model | Inputs | Interpretation |
|---|---|---|
| **M0: Basic business baseline** | A few available pre-outcome factors, e.g. amount requested, equity requested, team size or industry | How much existing metadata predicts |
| **M1: Smile baseline** | M0 + mean founder smiling/happiness | Baseline motivated by published smile studies |
| **M2: Multi-expression model** | M1 + a *small*, prespecified set of extra visible-expression features | Test incremental predictive information |

Optionally compare M2 using **Tip-Adapter-derived** versus **specialist FER-derived** features, provided the feature definitions are compatible. Do **not** use final investment amount, accepted deal terms, on-screen outcome captions, post-offer frames or other post-outcome information as predictors.

**Evaluation:** On a genuinely expanded pitch sample, use pitch-level / season-aware cross-validation and report **ROC-AUC**, **PR-AUC** when appropriate, and **Brier score**, alongside baseline outcome prevalence, confidence intervals and the difference from M1. Keep model complexity low (e.g. regularised logistic regression). If only ~40 pitches are available, show simple descriptive comparisons and uncertainty; refrain from claiming reliable predictive improvement.

**Interpretation:** This is an **association/prediction** analysis. It cannot show that displaying any facial expression *causes* investors to fund a pitch. The business quality, casting and television-editing confounds remain.

## 8. Feasibility, deliverables and decision gates

### Minimum viable completion

1. Reproducible MKV → founder-face crop extraction pipeline for a defined set of pitches.
2. Annotated face-image dataset with **person-disjoint** support/validation/test partitions, class counts, and documented annotation agreement.
3. A functioning **Tip-Adapter** implementation based on course Paper #21.
4. Controlled evaluation against **zero-shot CLIP** and **one specialist FER baseline**.
5. Pitch-level expression summaries and a **small, clearly labelled exploratory** funding comparison.
6. Report discussing domain shift, identity leakage, label ambiguity, TV editing, and future scaling.

### Stretch deliverables, in order

1. Expand the funding dataset to **200+** pitch records with reliable videos and founder identification; progress toward **300–500** if feasible.
2. Perform a season-aware funding prediction comparison, M0/M1/M2.
3. Add short-window temporal smoothing or a video FER comparison (e.g. DFER-CLIP).
4. Test face-specific encoders, Tip-Adapter-F, or more label categories **only after** completing the core benchmark.

### Decision gates

- **Gate A — Data quality:** Can the pipeline reliably separate entrepreneurs from Sharks and preserve timestamps?
- **Gate B — CV validity:** Are human labels consistent enough, and does the person-disjoint benchmark support a meaningful comparison?
- **Gate C — Funding scale:** Can hundreds of pitches be processed and matched without unsustainable manual review?

Do not let failure at Gate C invalidate the whole project; RQ1 independently satisfies the computer vision learning objective.

## 9. Threats to validity and research ethics

- **Perceived vs felt emotions:** A facial-expression classifier cannot verify internal psychological states; use “displayed facial expression” or “perceived expression”, not definitive emotional diagnoses.
- **Identity leakage:** Nearby frames and the same founder across splits inflate measured recognition accuracy. Make **person-disjoint** evaluation mandatory.
- **Ambiguous labels/class imbalance:** Use clear annotation instructions, an uncertain class, overlap checks, class-wise metrics and fewer classes if needed.
- **Founder/shark filtering errors:** Verify identities; do not include Sharks in the entrepreneur feature dataset.
- **Speaking-related facial movements:** Talking can mimic surprise or change apparent smiling; analyse this failure mode.
- **Television editing and selection:** On-air shots are not a uniform or complete record of expressions. A pre-decision window mitigates, but does not remove, bias.
- **Funding outcome ambiguity:** “Offer made,” “on-air deal,” and “deal ultimately closed” are distinct targets. Declare which one is actually labelled.
- **Confounding:** No causal claims. Use only a small number of clearly defined pre-outcome controls.
- **Privacy, licensing and copyright:** Store episode videos securely; check rights for derivative face crops and model licences; seek university ethics/data-protection review where required. Share derived aggregate features/code only where rights permit.

## 10. Key references and resources

### Core course paper

1. Zhang et al. (2022), **Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification**, ECCV. <https://github.com/gaopengcuhk/Tip-Adapter>

### Facial-expression recognition benchmarks

2. **EmoNet** implementation and pretrained model information. <https://github.com/face-analysis/emonet>
3. Zhao and Patras (2023), **Prompting Visual-Language Models for Dynamic Facial Expression Recognition (DFER-CLIP)**, BMVC. <https://github.com/zengqunzhao/DFER-CLIP>
4. Zheng et al. (2022), **General Facial Representation Learning in a Visual-Linguistic Manner (FaRL)**, CVPR. <https://arxiv.org/abs/2112.03109>
5. Barrett et al. (2019), **Emotional Expressions Reconsidered** (cautions against equating facial movements with felt emotions). <https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856/>

### Pitch affect and funding: motivation, not claimed novelty

6. Stefanidis et al. (2025), **Founder smiles increase investor trust and funding**, *Scientific Reports*. <https://doi.org/10.1038/s41598-025-12544-z>
7. Hu and Ma (2025), **Persuading Investors: A Video-Based Study**, *Journal of Finance*. <https://www.nber.org/papers/w29048>
8. Warnick et al. (2021), **Express Yourself: Facial Expression of Happiness, Anger, Fear, and Sadness in Funding Pitches**, *Journal of Business Venturing*. <https://doi.org/10.1016/j.jbusvent.2021.106109>
9. Jiang, Yin and Liu (2019), **Can Joy Buy You Money?**, *Academy of Management Journal*. <https://doi.org/10.5465/amj.2017.1423>

### Data sources

10. Community *Shark Tank US* pitch/deal metadata: <https://github.com/satya-thirumani/shark-tank-us>
11. Original Shark Tank smile study's shared materials: <https://osf.io/q3vms/?view_only=8fb826c0e3eb46eea9389f0233e31545>

---

### One-paragraph supervisor pitch

We propose to apply **Tip-Adapter (ECCV 2022, course Paper #21)** to a new facial-expression recognition task using *Shark Tank US* founder footage. We will construct a small human-annotated dataset, compare **zero-shot CLIP, Tip-Adapter at multiple few-shot levels and a specialist FER model**, and use **person-disjoint evaluation** to test whether the models learn facial expressions rather than founder identity or video context. As a real-world application, we will investigate whether the resulting facial-expression measurements add information to a **smile-only investment-outcome baseline**. We will begin with approximately 40 pitches for CV development and seek to extend the automatically processed funding dataset to 200–500 pitches if practical. The principal assessed contribution is the **computer vision adaptation and benchmark**; the funding study is a linked, appropriately scaled downstream experiment.
