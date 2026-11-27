# Reading founders' faces: few-shot CLIP for facial expressions in *Shark Tank* pitches

Computer-vision course project (Cecilia Lo Cicero, Jan, Alissa Sharuda).

**RQ1 (main).** On founder faces from *Shark Tank US*, with **people kept apart** between
training and evaluation, how do zero-shot CLIP, Tip-Adapter (K = 1–32 shots and all 748 support
faces), a linear probe and the specialist model EmoNet compare at recognising four displayed
expressions: neutral, happy, surprised, negative? How much does a random (person-overlapping)
split inflate the scores? Our extension: **identity-normalised Tip-Adapter**, which subtracts
each founder's average face feature, with two controls.

**RQ2 (exploratory).** Do expression features add to a smile-only baseline for predicting
on-air investment outcomes? 56 pitches, pre-registered plan in
[`EXECUTION_PLAN.md`](EXECUTION_PLAN.md) ("RQ2 analysis plan").

## What is in this repository

| Folder / file | Content |
|---|---|
| `scripts/` | All code: data pipeline, labelling tools, models, evaluation |
| `annotations/` | Pitch timestamps, founder review, splits, expression labels (all manual work) |
| `annotations/four_class/` | The benchmark: 2,054 labelled faces, 748 support / 500 validation / 186 random test + 620 targeted test, person-disjoint ([README](annotations/four_class/README.md)) |
| `EXECUTION_PLAN.md` | Full record of every step, decision and number |
| `NEXT_STEPS.md` | Team plan and who does what |

**Not included:** the episodes, frames, face crops and anything derived from them (`data/`,
git-ignored), because the footage is copyrighted. Team members share these privately.

## Setup

Python 3.14 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python scripts/<script>.py --help
```

Apple-silicon GPUs (MPS) are used when available. Heavy jobs were run with
`nice -n 10 … --threads 4`.

## Pipeline (in order)

| Step | Script(s) | Output (in `data/`) |
|---|---|---|
| 1. Pitch timestamps | `contact_sheets.py`, `prefill_pitches.py` → `annotations/pitches.csv` | 56 pitches, 4 timestamps each |
| 2. Frames and shots | `extract_frames.py` | 29,914 frames, 13,935 shots |
| 3. Faces | `detect_faces.py` (InsightFace) | 46,051 faces + embeddings |
| 4. Sharks and founders | `cluster_faces.py`, `shark_gallery.py`, `founder_review.py`, `assign_founders.py` | 16,792 faces of 90 founders |
| 5. Crops and splits | `make_crops.py`, `make_splits.py` | face (1.5×) and wide (3×) crops; person-disjoint splits |
| 6. Labels | `label_tool.py`, `score_round2.py`, `sample_*.py`, `compare_labels.py`, `adjudicate.py`, `prepare_four_class_data.py` | `annotations/expression_labels.csv`, `annotations/four_class/` |
| 7. Models | `clip_features.py`, `clip_zeroshot.py`, `clip_tip_adapter.py`, `identity_norm.py`, `linear_probe.py`, `emonet_predict.py`, `emonet_map.py`, `calibrate.py`, `fusion.py` | `data/features/`, `data/predictions/` |
| 8. Evaluation | `evaluate.py`, `leakage_check.py`, `crop_compare.py`, `error_analysis.py`, `face_grid.py` | `data/results/` |
| 9. Funding (RQ2) | `rq2.py` | `data/results/rq2/` |

Some scripts were used once and are not called by other code. They are kept because they
record how the labels and results were produced: `sample_fear.py`, `sample_rare.py`,
`sample_sad.py`, `combine_new_label_samples.py`, `find_fear_only_candidates.py`,
`make_adjudication_pack.py`, `make_review_sheets.py`, `make_support_train_subset.py`,
`phase2_founders.py` (support-size ablation), `phase3_test_predictions.py` (test-set predictions).

Rules we keep: every setting is chosen on **validation** founders; the test set is scored
**once**, after the settings are written down in `EXECUTION_PLAN.md`; `post_decision` faces are
never used for funding prediction.

## Evaluating predictions

All models write one CSV per run in the shared format

```
face_id, view, method, backbone, K, seed, p_neutral, p_happy, p_surprised, p_negative, pred
```

(`K` and `seed` empty for zero-shot CLIP and EmoNet; an optional `norm` column marks identity
normalisation). Then:

```bash
uv run python scripts/evaluate.py --split validation --ref zeroshot data/predictions/<files>.csv
uv run python scripts/make_fake_predictions.py   # fake files to test the analysis scripts
```

`evaluate.py` reports macro-F1, accuracy, per-class precision and recall, confusion matrices,
the spread over support draws, and 95% CIs from a bootstrap over **founders**; the random and
targeted test sets are always separate.

## Licences and ethics

Code: see [`LICENSE`](LICENSE). InsightFace pretrained models are for non-commercial research
only; EmoNet is CC BY-NC-ND 4.0. Expression labels describe **displayed** expressions, not
felt emotions. No footage, frames or face crops are distributed.
