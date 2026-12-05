# Scripts

Every script runs from the repository root, for example `uv run python scripts/evaluate.py --help`,
and starts with a docstring that explains its inputs, outputs and options in more detail.

Anything that touches frames, face crops, CLIP features or per-face predictions needs the private,
git-ignored `data/` folder (the footage is copyrighted). From a fresh clone you can run
`prepare_four_class_data.py`, inspect the committed tables in [`results/`](../results/README.md), and
run the tests. The exact script behind each published number is listed in
[`results/README.md`](../results/README.md).

## Glossary

The docstrings use a few labels from the project plan ([`EXECUTION_PLAN.md`](../EXECUTION_PLAN.md)):

| Term | Meaning |
|---|---|
| **support / validation / test** | The three person-disjoint splits: 45 founders whose labelled faces are the only training data, 18 founders used for every choice, 27 founders scored once at the end |
| **random / targeted test** | The two test sets of the same 27 founders: 186 faces with the natural class mix, and 620 faces that add rare-class faces |
| **K** | Labelled support faces per class (1, 4, 8, 16, 32 or "all") |
| **Founder mean / identity normalisation** | Our method: subtract each founder's mean CLIP feature, computed from their unlabelled faces (`identity_norm.py`) |
| **Phases 1–2** | Model development on validation founders: zero-shot CLIP, EmoNet, Tip-Adapter, linear probe |
| **GATE** | The point (20 Nov) at which every setting was frozen, before any test face was scored |
| **Phase 3** | The single test run at the GATE settings |
| **Phase 4 / post-GATE** | The pre-registered extension tried after the GATE (identity directions, memory rescaling, shot smoothing); its test results are reported separately |
| **Gate A / Gate B** | Earlier checkpoints: founder identification checked (Gate A), labelling agreement checked (Gate B) |
| **B2, B5, D4, …** | Task (B) and decision (D) numbers from the team plan |

## Pipeline at a glance

```
extract_frames → detect_faces → cluster_faces → shark_gallery → founder_review → assign_founders → make_crops
     → labelling tools → prepare_four_class_data → clip_features / emonet_predict
     → models (zero-shot, Tip-Adapter, probe, fusion) → evaluate → figures and results/
```

## 1. From footage to founder faces

| Script | What it does |
|---|---|
| `contact_sheets.py` | Timestamped thumbnail sheets for finding where each pitch starts and ends |
| `extract_frames.py` | One frame per second per pitch, shot cuts with PySceneDetect, frame manifest |
| `detect_faces.py` | Face detection and ArcFace embeddings for every frame (InsightFace `buffalo_l`) |
| `cluster_faces.py` | Clusters faces per pitch and across pitches; faces seen in several pitches are Shark candidates |
| `shark_gallery.py` | Builds a gallery of the Sharks and flags Shark faces everywhere |
| `founder_review.py` | Per-pitch person clusters and review sheets for confirming who the founders are |
| `assign_founders.py` | Final founder face set from the reviewed `annotations/founders.csv` |
| `make_crops.py` | Face crop (1.5× the detector box) and wide crop (3×) for every founder face |
| `make_splits.py` | Person-disjoint support / validation / test split by whole pitch; refuses to overwrite |

## 2. Expression labels

| Script | What it does |
|---|---|
| `label_tool.py` | Keyboard tool for labelling one face crop at a time (six expressions + uncertain, plus tags) |
| `compare_labels.py` | Agreement and Cohen's kappa between two annotators, with a sheet of disagreements |
| `adjudicate.py` | Annotators settle their disagreements together; writes the adjudicated labels |
| `score_round2.py` | Scores crops with HSEmotion, only to find candidates for the rare-class rounds |
| `sample_rare.py`, `sample_sad.py` | Blinded candidate batches for rare expressions |
| `combine_new_label_samples.py` | Merges the post-Round-1 samples into one labelling queue |
| `sample_fear.py`, `find_fear_only_candidates.py` | Fear-candidate search; its labels are outside the benchmark |
| `prepare_four_class_data.py` | Builds the four-class benchmark (`annotations/four_class/`) from the six-class labels |
| `make_support_train_subset.py` | Support-only training manifest with capped majority classes |

## 3. Features and models

| Script | What it does |
|---|---|
| `clip_features.py` | Encodes every crop with CLIP (RN50, ViT-B/16) once and saves the features |
| `clip_zeroshot.py` | Zero-shot CLIP from text prompts |
| `prompt_tuning.py` | Chooses among a few pre-defined prompt recipes on validation |
| `clip_tip_adapter.py` | Tip-Adapter: zero-shot CLIP plus a cache of K labelled support faces |
| `linear_probe.py` | Logistic regression on the CLIP features of the support faces |
| `identity_norm.py` | **Our method:** founder-mean normalisation, plus the global-mean and random-founder controls |
| `emonet_predict.py` | Runs the pretrained EmoNet (8 classes) on the crops |
| `emonet_tune_crop.py` | Chooses EmoNet's crop size on validation |
| `emonet_map.py` | Maps EmoNet's 8 classes to our 4 |
| `calibrate.py` | Per-class bias correction for the models that never saw our labels, fitted on support |
| `fusion.py` | Selects and stacks zero-shot CLIP, EmoNet and the probe, choosing everything on support |
| `fusion_refit.py` | Refits the frozen combined model on support + validation (used for RQ2) |
| `shot_smoothing.py` | Averages a face's prediction with the same founder's nearby faces (Phase 4) |
| `memory_votes.py` | How Tip-Adapter's memory turns similarities into votes (helper for Phase 4) |

## 4. Experiments

| Script | What it does |
|---|---|
| `rescore_validation.py` | Rescores every Phase 1–2 validation run with the shared scorer, before the GATE |
| `phase2_tip_adapter.py` | Tip-Adapter K-curve, identity normalisation vs controls, ablations (validation) |
| `phase2_founders.py` | Ablation: support faces drawn from many vs few founders (validation) |
| `crop_compare.py` | Face crop vs wide crop (validation) |
| `phase3_test_predictions.py` | Test predictions at the frozen GATE settings; chooses nothing |
| `identity_diagnostic.py` | Why Tip-Adapter's memory fails: how much CLIP similarity follows the person |
| `leakage_check.py` | Score inflation when the same founders appear on both sides of a split |
| `leakage_norm.py` | Whether identity normalisation reduces that inflation |
| `phase4_identity_subspace.py` | Phase 4: removes identity directions from the features (validation) |
| `phase4_memory.py` | Phase 4: alternative memory votes for Tip-Adapter (validation) |
| `phase4_test.py` | Phase 4: the single post-GATE test run; stops unless it reproduces the frozen settings |

## 5. Evaluation and analysis

| Script | What it does |
|---|---|
| `predictions.py` | Shared helpers and the prediction file format used by every model |
| `evaluate.py` | The one scorer: macro-F1, per-class scores, confusion matrices, founder-bootstrap CIs |
| `error_analysis.py` | Scores split by talking, turned and occluded tags, sharpness and face size |
| `human_vs_model.py` | Agreement of each model with one annotator, compared with human–human agreement |
| `rq2.py` | Exploratory funding analysis, following the pre-registered plan |

## 6. Figures and exports

| Script | What it does |
|---|---|
| `plot_paper.py` | **All figures of the final report**; `--public` writes the copy without face images |
| `plot_poster.py` | Charts and images for the A0 poster |
| `plot_k_curve.py`, `plot_identity_norm.py`, `plot_confusion.py`, `plot_feature_map.py` | Result figures for `results/` |
| `export_results.py` | Copies the shareable tables and figures into the committed `results/` folder |
| `export_deck_embedding.py` | Data for the interactive 3D slide (`presentation/faceoff.html`) |
| `pipeline_figure.py` | Pipeline diagram `figures/pipeline.png` (an earlier design; the report's version is in `plot_paper.py`) |
| `face_grid.py` | Grids of faces with each model's prediction (old draft; contains face crops, so it stays local) |
