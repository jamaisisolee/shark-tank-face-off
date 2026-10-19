---
title: "Pitch Affect and Funding: A Few-shot CLIP Research Proposal"
subtitle: "Evaluation of Tip-Adapter, refined project design and literature review"
date: "18 October 2026"
---

## Summary

The refined project asks two linked questions. First, can a few-shot CLIP cache model (Tip-Adapter) reliably measure entrepreneurs' displayed affect in TV pitch footage, and what does it take? Second, does that displayed affect predict whether a startup gets an offer, and on what terms, beyond what the pitch says and the business fundamentals?

**Why it is worth doing.** The funding question has already been asked with commercial, fixed-label tools: Face++ on 1,139 accelerator videos ([Hu and Ma, 2025](https://www.nber.org/papers/w29048)) and on 1,091 Shark Tank pitches ([Stefanidis et al., 2025](https://grid.ucy.ac.cy/assets/files/publications/pdfs/Stefanidis2025.pdf)). Your contribution is the measurement side: an open, adaptable few-shot model that can learn pitch-specific states, plus a validity study none of those papers ran.

**What changes from the original idea**

- Split it into a measurement study (RQ1) and a prediction study (RQ2). RQ1 stands on its own even if RQ2 finds nothing.
- Keep basic expressions (happy, sad, surprised) for benchmarking, but add the states investors respond to: enthusiasm, confidence, nervousness, plus valence and arousal.
- Use "offer received" as the main outcome; "deal" also depends on the founder accepting.
- Treat investor reactions in the Q&A as a mediator measured before the first offer, never as a predictor; otherwise the model reads the decision off the sharks' faces.
- Make pitch content and business fundamentals the baseline that affect features must beat.
- Design for TV editing, a small sample (about 1,000 pitches) and many candidate features from day one.

**Deliverables**

1. An annotated, person-disjoint test set of Shark Tank face frames with affect labels.
2. A benchmark of Tip-Adapter variants against zero-shot CLIP, face-specific encoders and off-the-shelf tools.
3. A pitch-level feature dataset (face, voice, body, text) with business controls.
4. Prediction and regression results on offers and deal terms.
5. Reproducible code.

## 1. The Tip-Adapter paper: what it gives you and where it stops

Tip-Adapter is a good, cheap starting point for the emotion-measurement module, but it was built and tested as an image classifier on object and scene benchmarks. Faces, video and small labeled sets, which define your project, are exactly what the paper did not test.

**What the method does.** It builds a key-value cache from K labeled images per class: CLIP image features are the keys, one-hot labels the values. At test time, a query image votes over the cache by similarity, and that vote is added to CLIP's zero-shot text classifier:

logits = α · φ(f_test · F_trainᵀ) · L_train + f_test · W_cᵀ,  with φ(x) = exp(−β(1 − x))

α weighs the few-shot cache against CLIP's prior; β sets how sharply only the closest cached images count. Tip-Adapter-F unfreezes the keys and fine-tunes them for about 20 epochs, keeping values and both CLIP encoders frozen.

**Strengths for your use**

- No training is needed for a first emotion classifier, and adding a class means adding images to the cache. This suits custom, pitch-specific labels such as "nervous" or "confident".
- It is cheap. On 16-shot ImageNet (Table 1), Tip-Adapter reaches 62.03% with zero training; Tip-Adapter-F reaches 65.51% after 5 minutes, versus 14h 40min for CoOp.
- α is interpretable. The paper advises a larger α when the downstream domain is far from CLIP's pre-training, which is your case: facial expressions are a narrow, fine-grained domain.
- The cache is inspectable. You can show which labeled frames drove each prediction, which directly serves your question of what the model picks up on.
- Training-free construction held up better under distribution shift (Table 5), relevant because TV footage differs from emotion datasets.

**Limitations that matter here**

- **Static images only.** There is no temporal modeling. Expressions unfold over seconds, so you need frame sampling and aggregation on top.
- **No faces in the benchmarks.** None of the 11 datasets is a facial-expression set. CLIP's global features encode identity, pose, lighting and background strongly, so a nearest-neighbor cache can retrieve "same person, same studio" rather than "same expression". This identity confound is the biggest technical risk (Section 6).
- **Hyperparameter selection.** α and β ablations are reported on the ImageNet test set, and the paper does not describe a held-out validation protocol. Later work argues this inflates adapter results (Section 10), so you need a strict validation split.
- **Weak default backbone.** Headline results use ResNet-50; larger backbones help a lot (Table 3: 70.75% with ViT-B/16). For faces, test ViT-L/14 or a face-specific CLIP-style encoder.
- **Training-free gains plateau.** With 128 shots, Tip-Adapter only rises to 63.15%, while Tip-Adapter-F reaches 69.74% (Table 4). With hundreds of labeled faces per class, fine-tuning or a linear probe will likely win.
- **One label per image, uncalibrated scores.** Emotions are often blended, and logits are not probabilities. Downstream features need calibration (for example temperature scaling on validation data).

**Inconsistencies to know before citing numbers**

- The paper's Section 4.2 gives CoOp's gain as +2.26%; Table 1 shows +2.62%. The 16-shot fine-tuning gain is +3.44% in the text but +3.48% in Table 2; Table 4 lists Tip-Adapter-F 16-shot as 65.47% versus 65.51% elsewhere.
- The paper's Section 3.2 announces two differences from CLIP-Adapter and lists three. The activation is called Eq. (7) but is Eq. (8). The inverse of W~c~ is used although W~c~ is N × C, so a pseudo-inverse is meant.
- The paper's Section 4.4 says α was varied from 0 to 5, but Table 4 stops at 4.0.
- Some citations point to the wrong work: t-SNE is cited as the CLIP paper, ImageNet-Sketch as the ImageNet-A paper, and AdamW as Adam.

None of these change the conclusions; cite table values rather than prose.

**How each component maps onto your project**

| Paper component | In your project |
|:-------------------------------|:-----------------------------------------------------|
| Keys: CLIP features of K images per class | Features of K face crops per affect class, drawn from many different people |
| Values: one-hot labels | Affect labels; can be soft labels averaged over several raters |
| Text classifier from prompts | Prompts such as "a photo of a person with a surprised facial expression" |
| α residual ratio | Trust in in-domain examples versus CLIP's prior; expect above the ImageNet optimum of 1.0 |
| Tip-Adapter-F | Option once a few hundred annotated pitch frames exist |
| Image-level prediction | Frame-level scores, aggregated into pitch-level features |

## 2. The original idea: what works and what to fix

The idea is sound and timely: several studies already find that displayed affect relates to funding. As stated, though, it mixes a measurement question with a prediction question, and six threats would undermine either answer unless they are designed in.

**What is strong**

- Shark Tank shows both sides of a real, high-stakes negotiation on camera. One study used 4,893 investor–entrepreneur interactions from the show ([Jetter and Stockley, 2021](https://www.iza.org/publications/dp14069)).
- The signal exists. In accelerator videos, one standard deviation more positivity goes with 3 percentage points higher funding probability, 35% above an 8.52% base rate ([Hu and Ma](https://www.nber.org/system/files/working_papers/w29048/w29048.pdf)). On Shark Tank, one standard deviation more smiling goes with 1.47 times higher funding odds ([Stefanidis et al.](https://grid.ucy.ac.cy/assets/files/publications/pdfs/Stefanidis2025.pdf)).
- The Tip-Adapter angle is new. Prior pitch studies used Face++ or FaceReader with fixed label sets they could not adapt or inspect.

**Threats and fixes**

| Threat | Why it matters | Fix |
|:----------------|:----------------------------------|:----------------------------------|
| Editing and reverse causality | Episodes are edited after the outcome is known; shot choice can follow the story (a nervous close-up before a rejection) | Use the opening monologue first; add editing proxies (cut rate, close-up share, face screen time) as controls |
| Leakage from investor reactions | Sharks' faces in the Q&A partly show the decision forming | Time-lock all predictors to before the first offer or first "I'm out"; study investor affect separately (RQ3) |
| Small sample, many features | Roughly 1,000 pitches against dozens of affect features invites false positives | Pre-register five primary features; regularize; validate on later seasons |
| Construct validity | Facial configurations do not map one-to-one onto felt emotions | Call the measure "displayed affect"; validate it against human raters on in-domain frames |
| Selection and outcome definition | Contestants are screened for TV; a handshake deal on air is not a closed deal | Use offer received as the main outcome; report on-air deals second |
| Confounding by business quality | Founders with stronger sales may simply be more relaxed | Control for sales, ask, valuation, patents, debt and industry; run omitted-variable sensitivity bounds |

**On the label set.** "Happy, sad, surprised" are useful for benchmarking, but they are not what investors say they reward. Surprise is rare and often performed for TV. Investor-facing constructs are enthusiasm, confidence and preparedness; one classic study found preparedness, not displayed passion, drove VC decisions ([Chen, Yao and Kotha, 2009](https://academicnewsletter.sufe.edu.cn/info/361611)). Measure both layers and let the data say which one predicts.

## 3. Research questions and hypotheses

Three questions in priority order. RQ1 is the core contribution and is publishable whatever RQ2 finds.

**RQ1 — Measurement.** Can a Tip-Adapter-style few-shot CLIP model recognize displayed affect in TV pitch footage at human-level agreement, and what does it take (backbone, cache source, number of shots, prompts, temporal aggregation)?

- H1a: Zero-shot CLIP is weak on in-domain faces; an in-domain cache of 16 or more shots per class closes much of the gap.
- H1b: A face-specific encoder (FaRL) beats generic CLIP as the cache's feature extractor.
- H1c: Caches that share people with the test set inflate accuracy; person-disjoint evaluation lowers it.
- H1d: The best α is above ImageNet's 1.0, as the paper predicts for a large domain gap.

**RQ2 — Prediction.** In the pitch segment, do entrepreneurs' displayed-affect features predict receiving an offer and the deal terms (amount, equity, valuation relative to the ask), beyond business fundamentals and pitch content?

- H2a: Mean positivity relates positively to offers, replicating prior work.
- H2b: Peak joy helps, but time spent at peak has an inverted-U relation, as in Kickstarter studies.
- H2c: Displayed sadness relates negatively to offers.
- H2d: Affect features raise out-of-sample AUC above a model with business and text features alone.
- Exploratory: affect variability; gender differences in how delivery is rewarded.

**RQ3 — Interaction (exploratory).** How does affect change from pitch to Q&A, and is entrepreneur–investor affective synchrony linked to outcomes? Investor affect enters only as a mediator measured before the first offer.

## 4. Data

The unit of analysis is one pitch: one company's appearance in one episode. The primary sample is US Shark Tank; other national versions serve as robustness checks.

| Element | Source | Notes |
|:--------------|:----------------------------------|:----------------------------------|
| Episode video | Licensed digital copies or institutional streaming access | Episodes are copyrighted; store locally and share only derived features (Section 9) |
| Deal outcomes and sharks | [All Shark Tank (US) pitches & deals](https://www.kaggle.com/datasets/neiljs/all-shark-tank-us-pitches-deals) (seasons 1–8), extended from public trackers | Verify every row against the episode |
| Business controls | Coded from the episode: ask, equity offered, implied valuation, last-year sales, patent, debt, industry, season, team size and gender | [Stefanidis et al.](https://grid.ucy.ac.cy/assets/files/publications/pdfs/Stefanidis2025.pdf) coded similar controls for 1,091 pitches with Krippendorff's α of 0.94, and posted their Shark Tank data and code on OSF |
| Affect labels | Your own annotation (below) | The test set for RQ1 |

**Outcomes**

- Offer received (primary): at least one shark makes an offer. This isolates the investor's decision.
- Deal on air: an offer is accepted. It also reflects the founder's choice.
- Terms, conditional on a deal: amount, equity, and final valuation divided by asked valuation.
- Number of sharks making offers, as a measure of competition.

**Annotation plan** (sizes are proposals to adjust)

1. Frame-level set: about 2,000 face crops from about 200 pitches, stratified by season, gender and apparent ethnicity. Three raters each label 7 basic expressions, 3 pitch states (enthusiastic, confident, nervous), and valence and arousal on 1–7 scales.
2. Split by person, so no individual appears in both the cache and the test set. Target Krippendorff's α of at least 0.67 per label.
3. Pitch-level set: about 150 one-minute clips rated for enthusiasm, confidence and preparedness. These validate the aggregated features, as Hu and Ma did with crowd raters.

**Public datasets for benchmarking and caches.** Static faces: RAF-DB, AffectNet. Video faces: DFEW, FERV39k, MAFW. Body language: BoLD.

## 5. Pipeline: from episode to pitch-level features

Each episode is cut into segments, faces are tracked and assigned to roles, four modalities are scored over time, and the time series are summarized into one row per pitch.

*(Diagram: pitch pipeline — see the PDF or Word version.)*

Voice and text come from the segmented audio; face and body come from the role-tagged face tracks. Only frames before the first offer feed the RQ2 features.

| Stage | What it does | Suggested tools | Output |
|:------------|:--------------------------|:--------------------------|:--------------|
| 1. Segmentation | Splits each appearance into pitch monologue, demo, Q&A and negotiation | Manual timestamps (a few minutes per pitch) checked against transcript cues | Segment boundaries |
| 2. Face tracking | Detects faces at 1–5 frames per second and links them across shots | MTCNN or RetinaFace, plus face-embedding clustering | One face track per person |
| 3. Role assignment | Labels tracks as entrepreneur, shark or other | A small gallery of the recurring sharks | Role-tagged tracks |
| 4. Speaker attribution | Marks who is speaking when | Whisper-based transcription with speaker diarization | Speaking flags, transcript |
| 5. Affect module | Scores displayed affect per face frame (Section 6) | Tip-Adapter on CLIP ViT-L/14 or FaRL features | Calibrated frame scores |
| 6. Voice and body | Scores vocal arousal and valence; posture, gesture rate, head movement | emotion2vec; a 2D pose estimator | Time series |
| 7. Text | Scores preparedness (figures, customers, margins), sentiment and concreteness | Fixed-rubric LLM coding, validated on a hand-coded subset | Pitch-level text features |
| 8. Aggregation | Summarizes each segment: mean, peak, time at peak, variability, transitions | Your own code | One row per pitch |

**Two technical traps**

- **Speech distorts expressions.** An open mouth mid-word can read as surprise. Compute features separately for speaking and silent frames, or lean on upper-face cues while speaking.
- **Multiple faces per frame.** Team pitches and two-shots mix people. Aggregate per person first, then per team, as Stefanidis et al. did by averaging team members.

## 6. Making Tip-Adapter read faces: experiment plan

Treat the affect module as its own experiment: start from zero-shot CLIP, add the cache, then change one factor at a time. Every step is scored on the same person-disjoint, in-domain test frames.

**The ladder**

1. Baselines: zero-shot CLIP with emotion prompts; an off-the-shelf facial-expression model; action units from OpenFace fed to a simple classifier.
2. Tip-Adapter with a cache built from public data (RAF-DB or AffectNet), K = 1, 2, 4, 8, 16, 64 shots per class.
3. Tip-Adapter with an in-domain cache of Shark Tank frames, same K grid.
4. A mixed cache: public plus in-domain. This answers how many in-domain shots you actually need.
5. Tip-Adapter-F: fine-tune the cache keys on in-domain frames.
6. Backbone swap: CLIP RN50, ViT-B/16, ViT-L/14, then FaRL and EmotionCLIP features in the same cache.
7. Prompts: bare class names, prompt ensembles, then descriptions of facial actions ("corners of the mouth raised, cheeks lifted"), as DFER-CLIP does with LLM-written descriptions.
8. Stronger training-free and few-shot baselines on the same features: GDA and CLAP.
9. Time: single frames, then averaging features over 1–2 second clips, then a small temporal model.

**The identity confound, and how to test it**

CLIP features likely encode who someone is more strongly than a subtle change of expression; treat this as a hypothesis to test. A cache can therefore "recognize" emotion by retrieving the same person in the same shot.

- Build each class's K shots from K different people.
- Keep cache and test people disjoint; also report the inflated, person-overlapping score to show the size of the leak.
- Report an identity hit rate: how often the nearest cached key shows the same person rather than the same expression.
- Plot keys with t-SNE coloured by expression and by identity, before and after fine-tuning, mirroring the paper's Figure 7.

**Checking that it reads the face, not the context**

- Saliency or attention maps: weight should sit on mouth, eyes and brows, not the set or clothing.
- Occlusion: mask the mouth, then the eyes, and record the drop per class.
- Correlate outputs with action units, for example lip-corner pull (AU12) for smiles.
- Inspect the nearest cached frames for a sample of errors.

**Metrics and decision rule**

- Macro-F1, plus unweighted and weighted average recall (the standard in video expression benchmarks).
- Agreement with the majority human label (Cohen's κ) and calibration error.
- Per-group accuracy by apparent gender and skin tone.
- Go to RQ2 only with a module whose agreement with raters is close to raters' agreement with each other. Otherwise report RQ1 as the finding.

## 7. Prediction and inference strategy

Answer RQ2 twice: as out-of-sample prediction (do affect features add AUC?) and as interpretable regression (which features, which sign), both on top of business and text controls.

**Nested feature blocks**

| Model | Adds | Question it answers |
|:-------|:------------------------------------|:------------------------------|
| M0 | Business controls, season and shark-panel fixed effects | What fundamentals alone predict |
| M1 | Text and content features | Does what is said add to fundamentals? |
| M2 | Entrepreneur facial affect, pitch segment only | The core RQ2 test |
| M3 | Voice and body features | Do other nonverbal channels add more? |
| M4 | Investor affect before the first offer (exploratory) | Mediation, never prediction |

**Prediction.** Use season-blocked cross-validation: train on earlier seasons, test on later ones, so no future information leaks backward. Report AUC and Brier score with bootstrap confidence intervals for each step from M0 to M3. For reference, a published deal-prediction model on Shark Tank metadata reached about 62.5% accuracy ([STDD, via ICIMMI 2022](https://dl.acm.org/doi/pdf/10.1145/3590837.3590891)).

**Inference.** Fit a logit for offers, with standardized affect features and errors clustered by episode. Model terms with a two-part model: deal first, then amount and valuation ratio given a deal. Pre-register five primary features (mean positivity, peak joy, time at peak, mean negativity, variability) and apply a Holm correction; add squared terms to test the inverted-U hypotheses.

**Leakage rules**

- No predictor uses frames after the first offer or first "I'm out".
- Narrator voice-over and on-screen captions are excluded.
- Caches and frame classifiers never see test-season pitches.

**Robustness**

- Editing proxies as controls: cut rate, close-up share, entrepreneur face screen time.
- Omitted-quality sensitivity bounds (Oster 2019), as Hu and Ma report.
- Re-estimate with an alternative affect tool, to show results are not specific to your model.
- Leave-one-season-out estimates.
- Heterogeneity by founder gender; Hu and Ma find the penalty for low positivity is nine times larger for women in single-gender teams.
- Permutation check: shuffle affect features across pitches within each season; the gain over M1 should vanish.

## 8. Feasibility, effort and timeline

The project is feasible for a team of three or four over one semester (about 16 weeks), if annotation is scoped and the sample is capped near 1,000 pitches. Compute is modest because Tip-Adapter needs no training: building and querying a cache is two matrix multiplications.

*(Diagram: semester roadmap with 3 gates — see the PDF or Word version.)*

The third gate is the one that matters: if the affect module does not reach rater-level agreement, the measurement study becomes the paper.

**Effort estimates** (approximate; check on a 20-pitch pilot)

| Task | Size | Effort |
|:-------------------|:-----------------------------------------|:-------------------------|
| Frame extraction and face tracking | About 0.6 million frames at 1 fps; Stefanidis et al. had 670,000 from 1,091 pitches | Hours on a single GPU |
| Segment timestamps | 1,000 pitches at 2–3 minutes each | 35–50 hours, shared |
| Frame annotation | 2,000 crops, 3 raters, about 15 seconds each | About 8 hours per rater |
| Pitch-level ratings | 150 one-minute clips, 3 raters | About 8 hours per rater |
| Business controls | 1,000 pitches | Reuse the Stefanidis et al. OSF data where seasons overlap |
| Tip-Adapter ladder | Nine steps, many configurations | Minutes per run once features are cached |

**Workstreams**

- Data and annotation: access, segmentation, rater protocol, agreement.
- Vision: face tracking, the affect module, RQ1 experiments.
- Audio and text: transcription, diarization, voice and text features.
- Econometrics: controls, models M0–M4, robustness.

## 9. Ethics, legal and validity risks

None of these blocks a research project, but each needs a line in your ethics application. This is not legal advice; confirm the legal points with your university's data-protection and legal offices.

- **Construct validity.** A major review found that the same facial configuration can express several emotions, and that a scowl often communicates something other than an emotional state ([Barrett et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856/)). Claim to measure displayed, perceived expression, never felt emotion.
- **Demographic bias.** Expression models, CLIP included, perform unevenly across apparent age, gender and race, with race gaps largest in one recent benchmark ([Faces of Fairness, 2025](https://arxiv.org/html/2502.11049v2)). Report per-group accuracy and test group-by-affect interactions.
- **Copyright.** Episodes belong to the producers; even the public Kaggle dataset's author avoided pitch content for that reason. Keep video local, publish only derived features, and ask your library about research exceptions for text and data mining.
- **Personal data (GDPR).** Contestants are identifiable people, and inferred emotional states are sensitive. Pseudonymize, minimize retention, and ask the data-protection officer whether an impact assessment is needed.
- **EU AI Act.** It bans emotion recognition in workplaces and education, outside medical or safety uses ([FPF analysis](https://fpf.org/blog/red-lines-under-eu-ai-act-unpacking-the-prohibition-of-emotion-recognition-in-the-workplace-and-education-institutions/)). A TV pitch is neither, but one analysis notes the Act's research exemptions do not extend to the banned practices ([CASRAI](https://casrai.org/dictionary/term/eu-ai-act-article-5-prohibited-ai-practices)). Do not pilot the tool on students or employees.
- **Dual use.** Results could be used to screen founders or coach performed emotion. Hu and Ma find high-positivity startups underperform after funding, so frame findings as evidence of investor bias, not as a screening tool.

## 10. Literature: few-shot adaptation of CLIP

These papers set the baselines and protocols for RQ1. The two most important for you are GDA, a stronger training-free baseline, and CLAP, a warning about how adapters are tuned.

| Paper | What it does | Use in your project |
|:--------------------|:-------------------------------------------|:-------------------------|
| [Tip-Adapter](https://github.com/gaopengcuhk/Tip-Adapter) (Zhang et al., 2022) | Training-free key-value cache of few-shot features, blended with zero-shot CLIP | Your base method |
| [CLIP-Adapter](https://arxiv.org/abs/2110.04544) (Gao et al., 2021) | A small residual MLP adapter trained on few-shot data | Trained baseline; the Tip-Adapter paper frames it as a special form of its own cache |
| [CoOp](https://arxiv.org/abs/2109.01134) (Zhou et al., 2021) | Learns the prompt's context tokens | Prompt-learning baseline for emotion class names |
| [GDA](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7c40c5050bd029a3ea7ff8b01412f735-Abstract-Conference.html) (Wang et al., ICLR 2024) | Builds a classifier from class means and a shared covariance, no training; beats the best prior training-free method by 2.82 points on average at 16 shots | Drop-in training-free rival to the cache |
| [CLAP](https://openaccess.thecvf.com/content/CVPR2024/html/Silva-Rodriguez_A_Closer_Look_at_the_Few-Shot_Adaptation_of_Large_Vision-Language_Models_CVPR_2024_paper.html) (Silva-Rodríguez et al., CVPR 2024) | Shows adapters rely on large validation sets and grid search, and can fall below zero-shot under distribution shift; proposes a validation-free linear probe | Sets your tuning protocol; validation-free baseline |
| [ViFi-CLIP](https://arxiv.org/abs/2212.03640v2) (Rasheed et al., CVPR 2023) | Frame-level CLIP features plus pooling adapt CLIP to video with little extra machinery | Template for moving from frames to clips |

CLAP's critique matters most here. With about 2,000 labeled frames, a generous validation split for α and β is costly, so report how sensitive results are to both.

## 11. Literature: emotion recognition with deep learning

This is the toolbox for the affect module. FaRL and DFER-CLIP are the two to try first: one gives better face features for the cache, the other shows how to add time and descriptive prompts to CLIP.

| Paper | Modality | What it offers | Use in your project |
|:------------------|:-----------|:-------------------------------------|:---------------------|
| [FaRL](https://arxiv.org/abs/2112.03109v3) (Zheng et al., CVPR 2022) | Face images | CLIP-style image–text pretraining on LAION-Face plus masked image modeling; strong in low-data transfer | Face-specific encoder for the cache (H1b) |
| [DFER-CLIP](https://github.com/zengqunzhao/DFER-CLIP) (Zhao and Patras, BMVC 2023) | Face video | CLIP image encoder plus a temporal transformer; LLM-written descriptions of facial behaviour as class text; state of the art on DFEW, FERV39k and MAFW at publication | Temporal step and descriptive prompts |
| [EmoCLIP](https://arxiv.org/abs/2310.16640v2) (Foteinopoulou and Patras, FG 2024) | Face video | Trained on sample-level captions; beats CLIP by over 10% weighted average recall in zero-shot video expression recognition | Stronger zero-shot branch |
| [Exp-CLIP](https://github.com/zengqunzhao/Exp-CLIP) (Zhao et al., WACV 2025) | Face images and video | Trains only a projection head on unlabelled faces, guided by LLM knowledge; better zero-shot results than CLIP on seven in-the-wild datasets | Cheap upgrade to the text side |
| [EmotionCLIP](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Learning_Emotion_Representations_From_Verbal_and_Nonverbal_Communication_CVPR_2023_paper.html) (Zhang, Pan and Wang, CVPR 2023) | Video with context | Learns emotion representations from uncurated verbal and nonverbal communication; its linear probe beats supervised visual methods | Backbone for face-plus-body context |
| [BoLD / ARBEE](https://arxiv.org/pdf/1808.09568) (Luo et al.) | Body | 9,876 clips of 13,239 people annotated for bodily expressed emotion | Body-language features and benchmark |
| [emotion2vec](https://arxiv.org/pdf/2312.15185) (Ma et al., ACL Findings 2024) | Speech | Self-supervised speech emotion representation; strong with only a linear layer on top | Vocal arousal and valence |
| [Emotion-LLaMA](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c7f43ada17acc234f568dc66da527418-Abstract.html) (Cheng et al., NeurIPS 2024) | Audio, video, text | Multimodal LLM with emotion-specific encoders, trained on the MERR dataset | Multimodal baseline and natural-language explanations |
| [Barrett et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856/) (2019) | Theory | Review challenging the idea that facial movements reliably reveal specific emotions | Framing and limits of claims |
| [Faces of Fairness](https://arxiv.org/html/2502.11049v2) (2025) | Bias | Benchmarks bias across eight expression models, CLIP included | Fairness evaluation protocol |

## 12. Literature: pitches, displayed affect and funding

Positive delivery predicts funding across accelerators, Kickstarter and Shark Tank, but often non-linearly, and not necessarily because it signals a better company. Hu and Ma is your methodological template; Stefanidis et al. is your direct predecessor on Shark Tank.

| Study | Setting and size | How affect was measured | Main finding | Relevance |
|:----------------|:--------------|:--------------|:------------------|:--------------|
| [Hu and Ma](https://www.nber.org/system/files/working_papers/w29048/w29048.pdf) (Journal of Finance, 2025) | 1,139 accelerator application videos, 2010–2019 | Face++ at 10 fps; voice features; dictionary text measures; combined into one Pitch Factor | 1 SD more positivity, 3 points higher funding probability; positive pitchers underperform later; women judged more on delivery | Template for the three channels and for omitted-quality bounds |
| [Stefanidis et al.](https://grid.ucy.ac.cy/assets/files/publications/pdfs/Stefanidis2025.pdf) (Scientific Reports, 2025) | 1,091 Shark Tank pitches, plus Crunchbase and a 51-VC experiment | MTCNN face alignment, Face++ smile score, about 1 frame per second | 1 SD more smiling, 1.47 times the funding odds; trust mediation only tentative on Shark Tank | Closest prior work; reuse their controls; they list editing as a limitation |
| [Jiang, Yin and Liu](https://academicnewsletter.sufe.edu.cn/info/360067) (Academy of Management Journal, 2019) | 1,460 Kickstarter videos, over 8 million frames | FaceReader peak joy | Stronger peak joy helps, especially at the start and end; time at peak is inverted-U | Peak and phase features (H2b) |
| [Warnick et al.](https://ideas.repec.org/a/eee/jbvent/v36y2021i4s0883902621000197.html) (Journal of Business Venturing, 2021) | 489 crowdfunding pitches | Computer-aided coding of happiness, anger, fear, sadness | Inverted-U for happiness, anger and fear; sadness negative; more expression changes, more funding | Variability and sadness features (H2c) |
| [Tsay](https://discovery.ucl.ac.uk/id/eprint/10117864/) (Academy of Management Discoveries, 2021) | 12 studies, 1,855 participants | Silent video versus audio, video with sound, transcripts | Silent video best let viewers pick the real winners | Supports the visual channel |
| [Chen, Yao and Kotha](https://academicnewsletter.sufe.edu.cn/info/361611) (Academy of Management Journal, 2009) | Business plan competition, VC judges | Rated passion and preparedness | Preparedness, not passion, drove funding | Why text-based preparedness is a key control |
| [Pollack, Rutherford and Nagy](https://ideas.repec.org/a/sae/entthe/v36y2012i5p915-939.html) (Entrepreneurship Theory and Practice, 2012) | 113 funded pitches from Shark Tank and Dragons' Den | Coded preparedness behaviour | Preparedness raises cognitive legitimacy, which raises amount funded | Deal-terms outcome |
| [Khurana and Lee](https://ideas.repec.org/a/kap/sbusec/v60y2023i2d10.1007_s11187-021-00598-y.html) (Small Business Economics, 2023) | Shark Tank transcripts | Sentiment analysis of judges and entrepreneurs | Evidence of gender bias in high-stakes pitching | NLP template on the same show |
| [Jetter and Stockley](https://www.iza.org/publications/dp14069) (IZA, 2021) | 4,893 Shark Tank investor–entrepreneur interactions | Gender match, not affect | Female sharks 30% more likely to engage with female founders | Investor-level unit for RQ3 |

## References

**Few-shot CLIP adaptation**

- Zhang et al. (2022). Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification. [Code](https://github.com/gaopengcuhk/Tip-Adapter)
- Gao et al. (2021). CLIP-Adapter. [arXiv](https://arxiv.org/abs/2110.04544)
- Zhou et al. (2021). Learning to Prompt for Vision-Language Models (CoOp). [arXiv](https://arxiv.org/abs/2109.01134)
- Wang et al. (2024). A Hard-to-Beat Baseline for Training-free CLIP-based Adaptation (GDA). ICLR. [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7c40c5050bd029a3ea7ff8b01412f735-Abstract-Conference.html)
- Silva-Rodríguez et al. (2024). A Closer Look at the Few-Shot Adaptation of Large Vision-Language Models (CLAP). CVPR. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Silva-Rodriguez_A_Closer_Look_at_the_Few-Shot_Adaptation_of_Large_Vision-Language_Models_CVPR_2024_paper.html)
- Rasheed et al. (2023). Fine-tuned CLIP Models are Efficient Video Learners (ViFi-CLIP). CVPR. [arXiv](https://arxiv.org/abs/2212.03640v2)

**Emotion recognition**

- Zheng et al. (2022). General Facial Representation Learning in a Visual-Linguistic Manner (FaRL). CVPR. [arXiv](https://arxiv.org/abs/2112.03109v3)
- Zhao and Patras (2023). Prompting Visual-Language Models for Dynamic Facial Expression Recognition (DFER-CLIP). BMVC. [Code](https://github.com/zengqunzhao/DFER-CLIP)
- Foteinopoulou and Patras (2024). EmoCLIP. IEEE FG. [arXiv](https://arxiv.org/abs/2310.16640v2)
- Zhao et al. (2025). Enhancing Zero-Shot Facial Expression Recognition by LLM Knowledge Transfer (Exp-CLIP). WACV. [Code](https://github.com/zengqunzhao/Exp-CLIP)
- Zhang, Pan and Wang (2023). Learning Emotion Representations from Verbal and Nonverbal Communication (EmotionCLIP). CVPR. [Paper](https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Learning_Emotion_Representations_From_Verbal_and_Nonverbal_Communication_CVPR_2023_paper.html)
- Luo et al. ARBEE: Towards Automated Recognition of Bodily Expression of Emotion in the Wild (BoLD). [arXiv](https://arxiv.org/pdf/1808.09568)
- Ma et al. (2024). emotion2vec. ACL Findings. [arXiv](https://arxiv.org/pdf/2312.15185)
- Cheng et al. (2024). Emotion-LLaMA. NeurIPS. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/c7f43ada17acc234f568dc66da527418-Abstract.html)
- Barrett et al. (2019). Emotional Expressions Reconsidered. Psychological Science in the Public Interest. [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6640856/)
- Faces of Fairness: Examining Bias in Facial Expression Recognition Datasets and Models (2025). [arXiv](https://arxiv.org/html/2502.11049v2)

**Pitches and funding**

- Hu and Ma (2025). Persuading Investors: A Video-Based Study. Journal of Finance 80(5). [NBER working paper](https://www.nber.org/papers/w29048)
- Stefanidis et al. (2025). Founder smiles increase investor trust and funding. Scientific Reports 15. [PDF](https://grid.ucy.ac.cy/assets/files/publications/pdfs/Stefanidis2025.pdf)
- Jiang, Yin and Liu (2019). Can Joy Buy You Money? Academy of Management Journal 62(6). [Record](https://academicnewsletter.sufe.edu.cn/info/360067)
- Warnick et al. (2021). Express Yourself. Journal of Business Venturing 36(4). [IDEAS](https://ideas.repec.org/a/eee/jbvent/v36y2021i4s0883902621000197.html)
- Tsay (2021). Visuals Dominate Investor Decisions about Entrepreneurial Pitches. Academy of Management Discoveries 7(3). [UCL](https://discovery.ucl.ac.uk/id/eprint/10117864/)
- Chen, Yao and Kotha (2009). Entrepreneur Passion and Preparedness in Business Plan Presentations. Academy of Management Journal 52(1). [Record](https://academicnewsletter.sufe.edu.cn/info/361611)
- Pollack, Rutherford and Nagy (2012). Preparedness and Cognitive Legitimacy in Televised Business Pitches. Entrepreneurship Theory and Practice 36(5). [IDEAS](https://ideas.repec.org/a/sae/entthe/v36y2012i5p915-939.html)
- Khurana and Lee (2023). Gender Bias in High Stakes Pitching: An NLP Approach. Small Business Economics 60. [IDEAS](https://ideas.repec.org/a/kap/sbusec/v60y2023i2d10.1007_s11187-021-00598-y.html)
- Jetter and Stockley (2021). Gender Match and the Gender Gap in Venture Capital Financing: Evidence from Shark Tank. IZA DP 14069. [IZA](https://www.iza.org/publications/dp14069)
- Offer and Deal-Quality Prediction using Machine Learning and Fuzzy Approach (2022), reviewing the STDD benchmark. [ACM](https://dl.acm.org/doi/pdf/10.1145/3590837.3590891)

**Data and regulation**

- All Shark Tank (US) pitches & deals. [Kaggle](https://www.kaggle.com/datasets/neiljs/all-shark-tank-us-pitches-deals)
- Future of Privacy Forum. Red Lines under the EU AI Act: emotion recognition. [FPF](https://fpf.org/blog/red-lines-under-eu-ai-act-unpacking-the-prohibition-of-emotion-recognition-in-the-workplace-and-education-institutions/)
- CASRAI. EU AI Act Article 5 prohibited practices. [CASRAI](https://casrai.org/dictionary/term/eu-ai-act-article-5-prohibited-ai-practices)
