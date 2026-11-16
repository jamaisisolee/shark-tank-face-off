# Round 2 handoff (16 November 2026)

Further rare-expression searches were added afterward; see `RARE_SEARCH_STATUS.md`
for the current seven-round counts and remaining annotation work.

The class decision (D4) was deliberately deferred. Round 2 uses the six labels and three tags
in `LABELLING_GUIDE.md`; no class has been merged or dropped.

## Prepared

- `annotations/label_round2.csv`: 300 blinded crops from 83 founders; support 150,
  validation 60, test 90; presentation 66, Q&A 114, post-decision 120.
- `data/label_pack_label_round2.zip`: local 6.6 MB pack for the second laptop (git-ignored).
- `annotations/labels/prelabels_round2.csv`: provisional working labels for all 300 crops,
  assigned to Jan using the guide's visible-cue rules and copied into
  `annotations/labels/jan.csv` as round 2.
  **Not yet human-reviewed.** Counts: neutral 172, happy 36, surprised 23, angry 27, sad 12, fear 4,
  uncertain 26. Tags: talking 142, turned 50, occluded 8.

## Selection protocol

`scripts/score_round2.py` scored all 15,345 good-quality founder crops with HSEmotion
`enet_b0_8_best_vgaf`, independent of the planned CLIP/Tip-Adapter/EmoNet benchmark.
The 15 MB ONNX weights are stored locally at `data/external/enet_b0_8_best_vgaf.onnx`
(SHA-256 `fa07e841fd06c7a67ee651ea4e6e4a3a2bb5695f47b37a7da50492526f59c898`).
Source: `https://github.com/HSE-asavchenko/face-emotion-recognition/raw/refs/heads/main/models/affectnet_emotions/onnx/enet_b0_8_best_vgaf.onnx`.
Probabilities are in `data/faces/round2_scores.parquet` and were used for selection only.
As a coarse check on Round 1, its top class matched 71% of adjudicated surprised images,
57% happy, 31% neutral, 29% fear, 25% angry, and 23% sad. This is not an experiment result.

`scripts/sample_round2.py` used seed 20261116. In each split it selected 30/12/18 crops
respectively for each of surprised, sad, fear, and angry, then 30/12/18 random crops:
60 candidates per rare class and 60 random (20%). It excluded all Round 1 faces and shots,
chose at most two candidates per founder per target class and seven total per founder, and
shuffled the order. The candidate class and model probabilities are absent from the labelling
sample. The private selection audit is `data/qc/round2_selection.csv`. Because Round 2 was
model-directed, its class mix must not be treated as a random estimate of expression prevalence.

## Still needed for final Round 2 labels

Jan's Round 2 rows are the pre-labels above (pending Jan's review). Cecilia still needs to label all
300 crops independently, following `LABELLING_GUIDE.md`:

```sh
uv run scripts/label_tool.py --annotator cecilia --sample annotations/label_round2.csv --round 2
```

Then compare, adjudicate, and export both rounds together:

```sh
uv run scripts/compare_labels.py --round 2 --annotators jan cecilia --sample annotations/label_round2.csv
uv run scripts/adjudicate.py --round 2 --annotators jan cecilia --sample annotations/label_round2.csv
uv run scripts/adjudicate.py --annotators jan cecilia --export-all
```

`--export-all` refuses to replace the Round 1 file until both answer sets cover every
sampled crop in Rounds 2–7 and all disagreements are settled. It retains the six original labels; merging
classes, if chosen later, belongs in a separate derived modelling column or file.
