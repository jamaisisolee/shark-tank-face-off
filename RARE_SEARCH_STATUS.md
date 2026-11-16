# Rare-expression search (16 November 2026)

At the user's request, five more targeted searches were added after Round 2, without making
the class-merging decision. Rounds 3–6 retained every reviewed crop. Round 7 was a
positive-only fear search: all non-fear candidates were skipped without annotation rows.

## Files and provenance

| Round | Sample | Crops | Pre-label source | Jan-file rows | Local crop pack |
|---|---|---:|---|---|---|
| 3 | `annotations/label_rare1.csv` | 360 | `annotations/labels/prelabels_rare1.csv` | `annotations/labels/jan.csv`, round 3 | `data/label_pack_label_rare1.zip` |
| 4 | `annotations/label_rare2.csv` | 180 | `annotations/labels/prelabels_rare2.csv` | `annotations/labels/jan.csv`, round 4 | `data/label_pack_label_rare2.zip` |
| 5 | `annotations/label_fear1.csv` | 300 | `annotations/labels/prelabels_fear1.csv` | `annotations/labels/jan.csv`, round 5 | `data/label_pack_label_fear1.zip` |
| 6 | `annotations/label_sad1.csv` | 300 | `annotations/labels/prelabels_sad1.csv` | `annotations/labels/jan.csv`, round 6 | `data/label_pack_label_sad1.zip` |
| 7 | `annotations/label_fear_only.csv` | 18 fear positives | `annotations/labels/prelabels_fear_only.csv` | `annotations/labels/jan.csv`, round 7 | — |

For Rounds 3–6 the provisional working labels are assigned to Jan in both the source
files and `jan.csv`. **These 1,140 rows are not yet independently human-reviewed** and
are not adjudicated reference labels. Cecilia has not labelled these rounds.
Round 1's 630 final labels were not changed.

## How images were found

`scripts/score_round2.py --model enet_b2_8` scored all 15,345 good-quality founder crops with
a second HSEmotion model. Its local ONNX weights are `data/external/enet_b2_8.onnx`, SHA-256
`180a9d4845b59393de4511598a0d1d34b705034691ea32959ce5009db7cf52b7`, from
`https://github.com/HSE-asavchenko/face-emotion-recognition/raw/refs/heads/main/models/affectnet_emotions/onnx/enet_b2_8.onnx`.
Both models are candidate selectors, separate from the CLIP/Tip-Adapter/EmoNet benchmark.

Round 3 (`scripts/sample_rare.py`, seed 20261117) ranked unseen shots by the geometric mean
of the two models' class probabilities. It targeted surprised, angry, sad, and fear: 80 crops
per target (20 support, 15 validation, 45 test), plus 40 random crops. A 15% ranking boost
favoured Q&A for fear and post-decision for sadness; other windows remained eligible. It
selected 360 crops from 80 founders, max two per founder per target and ten total.

Round 4 (`scripts/sample_rare_followup.py`, seed 20261118) focused on the weakest splits:
65 test fear candidates, 35 test sadness, 35 validation sadness, 25 support fear, and 20
random. It ranked unseen shots with the two-model score plus a small temporal-proximity
bonus to already labelled examples of the same class and founder. It selected 180 crops
from 53 founders, max three per founder per target and seven total.

Round 5 (`scripts/sample_fear.py`, seed 20261119) searched specifically for fear. It used
two independent HSEmotion rankings (`enet_b2_8` and `enet_b0_8_best_afew`), nearby frames
within 30 seconds of an already labelled fear example, and a random component. The 300
selected crops comprise 30 nearby, 240 model-ranked, and 30 random candidates from 64
founders (72 support, 67 validation, 161 test). There are at most eight per founder and
two nearby examples per founder. Of the 31 fear labels, 27 came from model-ranked crops,
four from nearby crops, and none from the random group. The third model's scores are in git-ignored
`data/faces/enet_b0_8_best_afew_scores.parquet`; its ONNX weights are in git-ignored
`data/external/enet_b0_8_best_afew.onnx`. The pre-labels contain 31 fear faces
in this batch (8 support, 14 validation, 9 test). All 300 classifications and tags are
retained in `prelabels_fear1.csv`.

Round 6 (`scripts/sample_sad.py`, seed 20261120) searched specifically for sadness, with
validation prioritized. It combined the geometric mean of two independent HSEmotion sadness
scores, nearby shots within 30 seconds of an existing sad example, and random picks. The
300 crops came from 62 founders: 144 validation, 86 support, and 70 test. The pre-labels contain 72 sad faces (25 validation, 24 support, 23 test); 60 came from model-ranked
crops, 10 from nearby crops, and two from random picks. All 300 classifications and tags
are retained in `prelabels_sad1.csv`.

Round 7 (`scripts/find_fear_only_candidates.py`) screened 240 unseen faces: 160 test, 40
validation, and 40 support. Candidate sheets and the full candidate index were written
only under `/private/tmp/cv_fear_only_review`. An initial visual pass marked 34 candidates;
a stricter second pass retained **18 fear positives only** (6 test, 8 validation, 4 support)
across eight founders. No non-fear candidate received a label row. The 18 positive rows are
assigned to Jan as provisional working labels; they have not been independently
human-reviewed. This positive-only sample has no negatives, so it
must not be used to estimate fear precision, prevalence, or an unbiased test result.

All seven samples use distinct face IDs; Rounds 5–7 use distinct shots with no
overlap with earlier sampled shots. The blinded sample CSVs contain no candidate
class or score; selection audits and score tables are in git-ignored `data/`. Model-selected
test crops are **not a random prevalence sample**. Rounds 4–7 also used existing test labels
for candidate discovery. Report these choices when describing the final evaluation set.

## Provisional counts

These are Round 1 final labels plus provisional Jan-file labels for Rounds 2–7. They are **not**
two-annotator or adjudicated counts.

| Label | Total | Support | Validation | Test | Test founders |
|---|---:|---:|---:|---:|---:|
| neutral | 957 | 372 | 217 | 368 | 27 |
| happy | 422 | 165 | 95 | 162 | 27 |
| surprised | 188 | 62 | 39 | 87 | 23 |
| angry | 101 | 33 | 28 | 40 | 15 |
| sad | 149 | 49 | 31 | 69 | 11 |
| fear | 90 | 27 | 42 | 21 | 10 |
| uncertain | 181 | 49 | 61 | 71 | 24 |

The latest fear-only search increased fear from 72 to 90, including test fear from 15 to 21.
The new test positives come from three founders; test fear now spans ten founders. Do not
relabel borderline faces to reach a target count.

For model training, `annotations/support_train_capped.csv` keeps 150 neutral, 120 happy,
and every rare-class support face (441 definite labels total). It leaves the full labels,
validation, and test sets intact. See `TRAINING_SUBSET.md` for the selection rule and
provisional-label status. This is a prepared manifest; no benchmark model uses it yet.

## Remaining annotation work

Cecilia needs to label the 300 Round 2, 360 Round 3, 180 Round 4, 300 Round 5, 300
Round 6, and 18 Round 7 crops independently (1,458 total), using the guide and
corresponding sample file with `--round 2`, `3`, `4`, `5`, `6`, or `7`.
If the study requires two **human** annotators, Jan must review and enter his own answers
for these 1,458 crops; the current Jan-file rows are provisional. Compare and adjudicate each
round before `scripts/adjudicate.py --annotators jan cecilia --export-all`. The exporter
refuses to replace `annotations/expression_labels.csv` while any sampled crop lacks two
answers or an adjudication where they disagree. No class merge has been applied.
