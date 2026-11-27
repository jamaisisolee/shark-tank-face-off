# Execution Plan

Historical execution record for the data pipeline and experiments in
[`Pitch_Affect_Funding_Revised_Proposal.md`](Pitch_Affect_Funding_Revised_Proposal.md).
This file records **what was done and when decisions were made**; later findings and open
paper work are in [`POST_PRESENTATION_UPDATE.md`](POST_PRESENTATION_UPDATE.md).
For a plain-language explanation of every step and script, see
[`PIPELINE_WALKTHROUGH.md`](PIPELINE_WALKTHROUGH.md) (local only — git-ignored).

_The initial status snapshot is from 18 November 2026; later dated updates follow below.
[`NEXT_STEPS.md`](NEXT_STEPS.md) and [`TOP_MARKS_PLAN.md`](TOP_MARKS_PLAN.md) are historical plans._

---

## 1. Current status

| Step | Status |
|---|---|
| 0. Contact sheets for locating pitches | ✅ Done (`scripts/contact_sheets.py`) |
| 1. Pitch boundary annotation + validation | ✅ Done — 56 pitches in `annotations/pitches.csv` (`n_founders` corrected 4 Nov) |
| 2. Frame extraction + shot detection | ✅ Done — 29,914 frames, 13,935 shots (`scripts/extract_frames.py`); boundary sheet checked by user 4 Nov |
| 3. Face detection + embeddings | ✅ Done — 46,051 faces in 95% of frames; 36,591 (79%) good quality (`scripts/detect_faces.py`) |
| 4. Shark gallery + founder identification (Gate A) | ✅ 4.1–4.5 done · Gate A passed (4 Nov) — D2 to be confirmed at team meeting (proposed: RQ2 scoped to 56 pitches) |
| 5. Crop format, sampling, splits, labelling guide | ✅ Done — face crops (1.5× box) and wide crops (3×, head + shoulders) for all 16,792 founder faces; splits fixed; guide final |
| 6. Expression labelling (Gate B) | ✅ Done — 7 rounds adjudicated, 2,088 six-class labels; four-class benchmark 2,054 faces (support 748 / val 500 / test 186 random + 620 targeted). **Frozen: tag `labels-v1`** (18 Nov) |
| 7. CV experiments — RQ1 | ✅ Phase 3 test evaluation complete (21 Nov) — `evaluate.py` run once on `test_random` (186 faces) and `test_targeted` (620 faces): combined model `0.597` / `0.651`, zero-shot ViT-B/16 `0.562` / `0.589`, EmoNet `0.509` / `0.453`, linear probe+ZS+founder norm `0.615` / `0.630`. `error_analysis.py`, `face_grid.py`, and test `face` vs `wide` crop comparison complete (`data/results/eval/`, `data/results/error_analysis/`, `figures/face_grid_test_random_*.pdf`). |
| 8. Funding analysis — RQ2 | ✅ Done (21 Nov) — `scripts/rq2.py` run on frozen `fusion_selected.csv`: primary (`presentation + qa`, 56 pitches) ROC-AUC M0 `0.48` / M1 `0.48` / M2 `0.55` ($\Delta$AUC `+0.07 [-0.06, +0.20]` for Got deal; `0.51` / `0.48` / `0.57`, $\Delta$AUC `+0.09 [-0.06, +0.22]` for $\geq 1$ offer); presentation-only robustness (`n = 53`) `0.52`–`0.54`. Exploratory, all CIs span 0 (`data/results/rq2/frozen_{primary,presentation}.md`). |

### Git state at the 18 November snapshot
- Work merged to `main` through PRs from `jan-data-prep` (latest at that time: #14).
- `data/` is git-ignored (copyrighted footage). Crops and metadata are shared privately as zips in `data/share/`.
- `PIPELINE_WALKTHROUGH.md` is git-ignored (stays local).

### Open decisions (need the user / team)
| # | Decision | Recommendation | Deadline |
|---|---|---|---|
| D1 | Primary RQ2 predictor window | ✅ 18 Nov: **presentation + qa** primary, presentation-only as robustness (see §2 Analysis windows) | — |
| D2 | Dataset B (200–500 pitches) | ✅ 18 Nov: **no Dataset B**. RQ2 is scoped to the 56-pitch exploratory analysis, stated in the report | — |
| D3 | Second annotator for double-labelling (~200 crops) | ✅ 5 Nov: **Jan and Cecilia both label all Round 1 crops** (calibration 1–50 first); per-person files `annotations/labels/<name>.csv` | — |
| D4 | Expression classes | ✅ 16 Nov: four modelling classes — neutral, happy, surprised, negative (angry + sad + fear). Keep the original six labels; exclude uncertain. Derived manifests: `annotations/four_class/`. | — |
| D5 | Ethics / data-protection sign-off; licences (InsightFace non-commercial; EmoNet TBC) | Check university requirements | Before report |

### Open housekeeping items
- [x] **CATEapp (S04E02, #166):** (confirmed correct by user 4 Nov) confirm `presentation_end` (`00:32:40`) is the first Shark
      line rather than a deliberately extended point. Fix the timestamp if not.
- [x] (confirmed by user 4 Nov) User scan of `data/qc/window_boundaries.jpg` (`pitch_start` frames show the founder in the Tank).
- [x] Removed the superseded Excel template and duplicate pitch export from the public tree.
- [ ] `data/contact_sheets/` still contains sheets for S09E01/S09E02 (videos removed) and none
      for S09E04. Regenerate with `uv run scripts/contact_sheets.py S09E04` if needed; sheets can
      be deleted once annotation is final.
- [x] SciPy added as an explicit dependency (4 Nov).
- [ ] Stale comment in `extract_frames.py::extract_frames()` still mentions `fps=1` trailing
      frames (code is correct).
- [ ] Optional sanity check in VLC: iSlide (53 s presentation), IceShaker (203 s),
      WeddingWagon (191 s).

---

## 2. Data and conventions

### Inventory
- **Videos:** `data/raw_episodes/*.mkv` — 14 episodes (S04E01–E04, S05E02–E04, S06E02, S06E04,
  S07E01, S07E03, S07E04, S08E01, S09E04). 720p, ~42 min each, mixed frame rates
  (29.97/59.94) → **always use timestamps, never frame indices.** Never modify, rename,
  re-encode or upload them.
- **Metadata:** `data/external/shark_tank_us.csv` (community Shark Tank US dataset; copy of
  the user's download). Join key: `Pitch Number` ↔ `dataset_pitch_number`. Per-pitch
  `<Shark> Present` columns are used for Shark identification; `Guest Name` is only filled on
  pitches the guest invested in.
- **Pitch annotations:** `annotations/pitches.csv` — 56 rows, 4 per episode,
  **90 founders** (29 solo, 22 pairs, 4 trios, 1 team of 5 — IceShaker). Outcomes: 29 `deal`,
  5 `offer_declined`, 22 `no_offer`; all agree with the dataset's `Got Deal`.

### Derived data (all git-ignored)
| File | Rows / content | Made by |
|---|---|---|
| `data/frames/frames.parquet` | 29,914 frames: window, shot_id, path | `extract_frames.py` |
| `data/faces/faces.parquet` + `embeddings.npy` | 46,051 faces: box, landmarks, quality flags; 512-d ArcFace | `detect_faces.py` |
| `data/faces/clusters.parquet` | face → pitch_cluster, global_cluster | `cluster_faces.py` |
| `data/faces/shark_gallery.npz` | one reference embedding per Shark/guest | `shark_gallery.py` |
| `data/faces/identity.parquet` | face → shark_label, shark_sim, shark_status | `shark_gallery.py` |
| `data/faces/founder_faces.parquet` | 16,792 founder faces: founder_id, source, sim, quality, window, shot | `assign_founders.py` |
| `data/crops/<ep>/<face_id>.jpg` + `crops.parquet` | 16,792 founder crops, 320 px, 1.5× box | `make_crops.py` |
| `data/external/emonet_src/emonet/` | EmoNet repo + weights (CC BY-NC-ND 4.0) | `git clone` |

### Manual annotation files (committed)
| File | Content | Status |
|---|---|---|
| `annotations/pitches.csv` | 4 timestamps, `n_founders`, outcome per pitch | ✅ |
| `annotations/shark_clusters.csv` | label per Shark candidate cluster | ✅ |
| `annotations/founders.csv` | role / founder number per person cluster | ✅ reviewed 4 Nov |
| `annotations/splits.csv` | split (support / validation / test) per pitch | ✅ fixed 4 Nov |
| `annotations/label_round1.csv` | Round 1 sample: 630 crops, labelling order | ✅ fixed 4 Nov |
| `annotations/expression_labels.csv` | expression label + tags + seconds per crop (append-only) | ⏳ Step 6 |

### `pitches.csv` columns
| Column | Meaning |
|---|---|
| `episode_id` | `SxxEyy`, matches the video file name |
| `dataset_pitch_number` | Unique pitch ID, join key to metadata |
| `company` | Dataset `Startup Name` |
| `n_founders` | People pitching in the Tank (manually verified; dataset's `Multiple Entrepreneurs` was wrong for 7 pitches; IceShaker and Acton corrected 4 Nov) |
| `pitch_start` | Founder first appears in the Tank (backstory excluded) |
| `presentation_end` | First Shark line spoken to the founder |
| `first_decision` | First concrete Shark offer or first "I'm out" |
| `pitch_end` | Founder leaves the Tank (exit interview excluded) |
| `onscreen_outcome` | `deal` / `offer_declined` / `no_offer` |
| `notes` | Team-only working column removed from the public `annotations/pitches.csv` on 27 Nov. |

Times are `HH:MM:SS` text, whole seconds; validated: ordered, non-overlapping, within video length.
Rows are in dataset order; on-air order = sort by `pitch_start`.

### Analysis windows
| Window | Range | Used for |
|---|---|---|
| `presentation` | `pitch_start` → `presentation_end` | RQ2 predictor window (primary or robustness — **decision D1**); CV |
| `qa` | `presentation_end` → `first_decision` | RQ2 (pre-decision window = presentation + qa); CV |
| `post_decision` | `first_decision` → `pitch_end` | **CV only — never used for funding prediction** |

Median lengths: presentation 108 s, Q&A 196 s, whole pitch ~9 min.

**Data per founder (4 Nov, final `founder_faces.parquet`, 90 founders):**

| Window | Faces used | Distinct shots per founder (median, min) | Founders < 10 shots |
|---|---|---|---|
| presentation | good only | 16, 5 | 11 / 90 |
| presentation | all (incl. flagged low quality) | 18, 9 | 2 / 90 |
| presentation + qa | good only | 43, 15 | 0 / 90 |
| presentation + qa | all | 48, 25 | 0 / 90 |

Shots, not frames, are the independent views. Presentation-only is thin for ~11 founders →
recommendation D1: presentation + qa primary. Per-founder table: `data/qc/founder_shots.csv`.

### Engineering conventions
- Python 3.14, dependencies via `uv add`; run scripts with `uv run scripts/<name>.py`.
- Scripts live in `scripts/`; paths resolved relative to repo root (`ROOT = Path(__file__).resolve().parent.parent`).
- Everything under `data/` is git-ignored (copyrighted footage and derivatives). Small manual
  annotations and code go in git.
- Scripts must be deterministic and re-runnable per pitch/episode; **never overwrite manual
  annotations** (guards in `cluster_faces.py` and `founder_review.py`).
- Quality and identity are **flagged, never deleted**, so thresholds can change without re-running.
- Heavy jobs: run at low priority with capped threads (`nice -n 10 … --threads 4`) — the user
  prefers to keep the laptop cool. All compute stays local (no Azure; footage is not uploaded).
- Disk: ~38 GB free as of 3 Nov 2026 — check before large outputs.

---

## 3. Steps in detail

### Step 2 — Frame extraction and shot detection ✅
**Script:** `scripts/extract_frames.py` · **Deps:** `scenedetect`, `pandas`, `pyarrow`

1. Per pitch, ffmpeg keeps the **first frame at or after each whole second** from
   `pitch_start` to `pitch_end` (full 720p JPEG, `-q:v 2`), named by episode time:
   `data/frames/<episode_id>/<episode_id>_<pitch>_t<seconds:06d>.jpg`.
2. Each frame gets a `window` from the timestamps.
3. **PySceneDetect** (`AdaptiveDetector`, min shot 0.5 s) at full frame rate → `shot_id`;
   lookup at t + 0.025 s.
4. Manifest `data/frames/frames.parquet`:
   `frame_id, episode_id, dataset_pitch_number, t_episode, t_pitch, window, shot_id, path`.

**Result (2 Nov):** 56/56 pitches, 29,914 frames (= durations exactly), 2.3 GB; 13,935 shots,
median shot 1.9 s per pitch (range 1.4–2.2 s; longest 15 s). Shark Tank cuts faster than the
2–5 s assumed; spot checks confirm the cuts are real. 128 shots are shorter than the 1 s frame
spacing and contain no frame. QC: `data/qc/shot_stats.csv`, `data/qc/window_boundaries.jpg`.

### Step 3 — Face detection and embeddings ✅
**Script:** `scripts/detect_faces.py [--threads 4]` · **Deps:** `insightface`, `onnxruntime`, `opencv-python`

1. **InsightFace `buffalo_l`** (SCRFD detector + ArcFace embeddings), CPU provider.
2. Per face: `face_id, frame_id, bbox, det_score, 5 landmarks, face_height_px, blur
   (Laplacian variance of aligned 112×112 crop), n_faces_in_frame, window, shot_id` + 512-d
   embedding. Per-episode cache in `data/faces/_episodes/`.
3. Quality flags (not deletion): `too_small` < **60 px**, `blurry` < **10**, `low_score` < **0.7**
   → `good_quality`. Chosen 3 Nov from `data/qc/face_quality.jpg`: ≥ 60 px faces are readable;
   the blur score mainly tracks darkness/background, so it is only a safety net; det_score < 0.7
   is almost all out-of-focus/background faces. Head pose is not flagged → `face turned` tag
   when labelling.

**Result (3 Nov):** 46,051 faces in 28,423/29,914 frames (95%); 36,591 good quality (79%;
per episode 71–84%) across 12,641 shots; per pitch min 330 / median 659 good faces (includes
Sharks). Good faces by window: presentation 6,250, Q&A 13,399, post-decision 16,942.
~2–4 min per episode with `--threads 4` at `nice 10`.

Licence note for report: InsightFace pretrained models are non-commercial research use only.

### Step 4 — Shark gallery and founder identification (Gate A)

**4.1 Clustering + Shark labels ✅** (`scripts/cluster_faces.py`)
Two-stage average-linkage clustering of good faces (per pitch, cosine distance 0.6, min 5
faces → 425 pitch clusters; then centroids across pitches, distance 0.5 → 139 global
clusters). 10 clusters span ≥ 2 pitches = 20,114 faces (55% of good faces). Names suggested by
Jaccard match with the metadata's per-pitch presence (guests expanded to their whole episode):
6 regular Sharks + 3 guests (Carter, Kutcher, Rodriguez) matched exactly; Mark/Kevin tied and
were resolved by the user; cluster 17 (back-of-head views) → `ignore`.
Labels: `annotations/shark_clusters.csv`. Purity check (`data/qc/shark_cluster_outliers.jpg`):
< 1% of faces far from their cluster mean; no frame has two faces in one Shark cluster.

**4.2 Shark gallery + flags ✅** (`scripts/shark_gallery.py`)
Gallery = mean of core faces (similarity ≥ 0.5 to own cluster mean; 98–100% of each cluster).
Every face compared only with **that pitch's panel**. `shark_status`: shark ≥ **0.25**,
uncertain 0.15–0.25 (excluded from founder data), not_shark < 0.15, ignore. Thresholds from a
borderline sheet (Shark-cluster faces p1 = 0.51; faces in other clusters p99 = 0.21).
All faces: 24,786 shark / 1,547 uncertain / 19,686 not_shark / 32 ignore; good faces:
20,335 / 785 / 15,439 / 32. 100% of labelled Shark-cluster faces → shark.
Founder-absorption check (`data/qc/pitch_person_check.csv`): only Acton flagged — its second
person appears only in wide shots → `n_founders` set to 1.

**4.3 Founder review sheets ✅** (`scripts/founder_review.py`)
128 person clusters (good not_shark faces) over 56 pitches; 273 good not_shark faces
unclustered. Within a pitch, clusters with centroid similarity ≥ **0.5** are suggested as the
same person; 0.4–0.5 shown as "maybe" only. Persons ranked by face count; top `n_founders` →
founders 1..n, rest `other`. Sheets: `data/qc/founder_review/` (one per pitch, air order; 12
faces evenly spaced in time, marked P/Q/D). After the 4 Nov corrections: 95 founder rows,
33 other; 31 pitches have exactly `n_founders` rows.

**4.4 User review ✅**
- Done (4 Nov): all "same person" merges + ValPark 307/308 confirmed; IceShaker 412/413 and
  BagBowl 87/88 are different people; `n_founders` IceShaker 1 → 5, Acton 2 → 1.
- Done (4 Nov): user went through all pitch sheets; no further `role` / `founder` changes
  needed beyond the merges and `n_founders` fixes above. All 128 rows `checked = y`
  (96 founder rows = 90 founders after merges, 32 other; no `mixed`). Founder numbers 1..n
  with no gaps in every pitch. Review time: **~20 min total** for 56 pitches (user estimate, 4 Nov).

**4.5 Founder faces ✅** (`scripts/assign_founders.py`)
1. Validate `founders.csv`: every row `checked`; founder numbers 1..n_founders per pitch with
   no gaps; `mixed` rows reported.
2. `founder_id = <pitch>_<n>` for all faces in confirmed founder clusters.
3. Assign the 273 unclustered good not_shark faces (and optionally lower-quality faces, flagged)
   to the nearest founder centroid **of the same pitch** if similarity ≥ threshold (pick from a
   borderline sheet, as in 4.2).
4. Output `data/faces/founder_faces.parquet` (face_id, founder_id, assignment source/sim).
5. Recompute the per-founder data table (§2) with confirmed founders.

**Result (4 Nov):** validation passed. Candidates = every non-Shark face of the pitch not in a
reviewed cluster, compared with all reviewed people of the pitch (founders + `other`); kept only
if a founder is the nearest person and sim ≥ threshold. Thresholds chosen by the user from
`data/qc/founder_borderline_good.jpg` / `_low.jpg`: **0.30** for good faces (kinds A
unclustered, B uncertain-Shark flag), **0.40** for low-quality faces (kind C, flagged). 1,085
candidates were nearest an `other` person and dropped. One face per founder per frame.
Output: **16,792 faces** — 14,486 cluster, 144 A, 715 B, 1,447 C (low quality); 90 founders.
Use `good_quality` to exclude kind C (always excluded from labelling).

**4.6 Gate A ✅ passed** (4 Nov)
Report: Shark/founder misassignment rate (rows changed in review ÷ rows), founders with no
usable close-ups (Acton-type), review minutes per pitch. Decide D2 (Dataset B).
- Misassignment: **6 / 128 person rows (4.7%)** needed a change (recount confirmed 18 Nov) — 4 IceShaker rows
  other → founder (`n_founders` 1 → 5), 1 Acton row founder → other (2 → 1), 1 ValPark
  "maybe" pair merged. All 6 "same person" merge suggestions were correct; 2 "maybe" pairs
  correctly kept apart. No Shark faces found among founders.
- Founders without usable close-ups: **none** — after 4.5 all 90 have ≥ 15 distinct shots
  (good faces) in presentation + qa (median 43).
- Review effort: **~20 min / 56 pitches ≈ 20 s per pitch** → ~1.5–2 h for 300 pitches;
  manual review is not a blocker for Dataset B (D2).

### Step 5 — Crop format, sampling, splits, labelling guide

**Result (4 Nov):**
- **Crops** (`scripts/make_crops.py`): square, centred on the detector box, side 1.5× the
  longer box side, 320 px JPEG q95, black padding outside the frame. Annotators and CLIP use
  the whole crop; EmoNet (trained on tight face boxes, 256 px) uses the centre 1/1.5
  (`make_crops.tight_box()`). 67% of crops are upscaled (source face < 213 px). 371 MB.
- **Splits** (`scripts/make_splits.py` → `annotations/splits.csv`, fixed): whole pitches
  assigned, best of 20,000 seeded draws balancing size, outcome, gender, ≥ 4 seasons per
  split. **Support 28 pitches / 45 founders · validation 12 / 18 · test 16 / 27.**
  Outcomes (founders deal/no_offer/declined): 26/15/4 · 9/8/1 · 16/9/2.
- **Round 1 sample** (`scripts/sample_round1.py` → `annotations/label_round1.csv`, fixed):
  7 good-quality crops per founder = **630**, distinct shots, spread over the founder's time on
  screen (all windows), random face per shot, shuffled order. By window: presentation 141,
  qa 231, post_decision 258. By split: 315 / 126 / 189.
- **Labelling tool** (`scripts/label_tool.py`): OpenCV window, crop only (no founder/window/
  outcome shown); tags t/f/o then label key 1–6/0 saves; `b` back; append-only CSV with
  seconds per crop; resumes; `--only-order` for calibration / double-labelling subsets.
- **Guide** (`LABELLING_GUIDE.md`): **draft**; to be agreed in the calibration session.
  **Labels (5 Nov): six emotions** — neutral, happy, surprised, angry, sad, fear (+ 0 uncertain,
  which also covers the rare disgust/contempt). Same six as EmoNet minus its disgust/contempt,
  so EmoNet maps directly. Earlier "other" label dropped; labelling restarts from calibration.

**Original plan:**
1. **Crop format (decide first):** the 112×112 ArcFace crop is too tight/small for CLIP (224)
   and EmoNet (256). Use one looser, higher-resolution crop (from bbox + landmarks, e.g. 1.3–1.5×
   the face box, 224–256 px) for **both** annotators and models, so they see the same image.
2. **Person-disjoint splits** over `founder_id` (~90 founders → roughly 50% support /
   20% validation / 30% test, e.g. ~44 / 17 / 26): co-founders of a pitch in the same split;
   fixed seed; balance outcomes and seasons.
3. **Labelling budget — two rounds, ~1,200–1,500 crops total (~15 per founder):**
   - Target per class (usable labels): support pool ~40, validation ~30, test ~60 from ≥ 10
     founders → **~130–150 per class**, ~550–600 minimum for 4 classes.
   - Use **≤ 2 examples per founder per class** in a support set (K = 16 from 16 distinct
     founders is unrealistic for rare classes).
   - **Round 1 (~600):** random stratified — ~7 per founder, spread over windows and seasons,
     ≤ 1 per `shot_id`. Measures the real class mix.
   - **Round 2 (~600–900):** targeted at rare classes, mined with a FER model **not** in the
     benchmark (e.g. HSEmotion / py-feat) and from the `post_decision` window (allowed for CV).
     Document the selection — it changes the test-set class mix.
4. **Labelling guide:** classes **neutral, happy/smiling, surprised, angry** + `uncertain`
   (blurry, turned, mid-word); "displayed expression, not felt emotion"; rules such as
   talking mouth ≠ surprise; 30–50 agreed example images. Extra tags per crop: **talking**,
   **face turned**, **occluded** (needed for the Experiment 3 error analysis).

### Step 6 — Expression labelling (Gate B)
1. Keyboard labelling tool (one crop at a time; number key = class; toggle keys for tags;
   logs time per crop) → `annotations/expression_labels.csv` (committed).
2. **Jan and Cecilia both label all 630 Round 1 crops** (after calibration on orders 1–50,
   stored as round `cal`, practice only); `scripts/compare_labels.py` → agreement, Cohen's
   kappa, disagreement sheet; settle disagreements (discussion or third-person tie-break).
   Round 2 overlap decided after Round 1. Cecilia used a 14 MB crop pack on her laptop;
   the one-time transfer script was removed from the public tree.
3. After Round 1, decide classes (D4): drop or merge a class heading for < ~60 test examples or
   < ~8 founders (e.g. merge fear into surprised, or angry + sad into "negative"). Never
   relabel borderline faces to balance classes.
4. **Time estimate:** guide + calibration 1–1.5 h (both); Round 1 45–60 min; Round 2 1–1.5 h;
   double-labelling 15–25 min; adjudication 30 min → **~3.5–5 h main labeller, ~1.5–2 h second
   person**. Sessions of 30–40 min; time the first 100 crops and re-estimate.

### Step 7 — CV experiments (RQ1)
0. **Environment check — do early, before labelling:** install PyTorch + CLIP (`open_clip`)
   on Python 3.14; load EmoNet weights; check EmoNet's licence.
   **Status 4 Nov:** torch 2.15.0 + open-clip-torch 3.3.0 installed; MPS (Apple GPU) works;
   OpenAI CLIP **RN50** (Tip-Adapter's default backbone) and **ViT-B/16** run zero-shot on
   founder crops. EmoNet cloned to `data/external/emonet_src/emonet/` with 5- and 8-class
   weights; licence **CC BY-NC-ND 4.0** (non-commercial, no derivatives — fine for coursework,
   mention in report). Classes (8): neutral, happy, sad, surprise, fear, disgust, anger,
   contempt — covers all four of ours. Input: tight face box resized to 256, RGB in [0, 1].
   Test run not done yet (needs user permission to execute the downloaded code). Tip-Adapter is small enough to
   re-implement on cached CLIP features (cache keys/values + α/β), which is likely easier than
   adapting the official ImageNet-style code — keep it faithful to the paper.
1. **Zero-shot CLIP** with prompt templates (tune templates on validation people only).
2. **Tip-Adapter** at K = 1, 4, 8, 16, 32, multiple support draws from different founders
   (≤ 2 per founder per class), plus **K = all**: the full 748-face support pool as the cache,
   no per-founder cap, one deterministic cache (decision 18 Nov); tune α/β on validation people only.
3. **EmoNet**; map to shared classes (or a documented common-label subset).
3b. **Face vs wide crop (RQ1 Part B):** rerun the CLIP methods (zero-shot, Tip-Adapter at every K)
   on `data/crops_wide/` (3× the face box, shifted down to show shoulders and upper chest) with the
   same face IDs, labels, splits and settings as the face view (`data/crops/`, 1.5× box). Needs a
   crop-view option in the CLIP scripts so the two views' features are saved separately. EmoNet stays
   face-only: its centre cut-out assumes the 1.5× crop, so the wide view would not show the face.
4. Metrics: macro-F1 (primary), per-class recall, confusion matrices, variability across draws;
   **95% CIs by founder-level bootstrap** (test set is only ~26 founders).
5. Leakage demo: random frame split vs person-disjoint; error analysis by tag (talking, turned,
   occluded), blur, face size, multiple founders in frame.
6. Freeze the selected model before Step 8.

### GATE — RQ1 settings and downstream model (drafted 20 Nov 2026 by Cecilia, before any test face was scored)

**Status: confirmed by the team on 20 Nov 2026.** Every setting below was chosen on
support or validation founders only. No test face has been scored. After confirmation, the test
sets are run **once** with exactly these settings; any later change is listed under "Deviations".
Validation scores: `scripts/rescore_validation.py` → `evaluate.py` →
`data/results/eval/{headline,tip_adapter,linear_probe}/validation/summary.md`
(500 faces, 18 founders; 95% CIs from 2,000 founder bootstrap samples).

**Frozen settings**

| Item | Setting | How it was chosen |
|---|---|---|
| Backbones | RN50 (Tip-Adapter's default) and ViT-B/16, both reported; ViT-B/16 is the main backbone | ViT-B/16 better on validation for every method |
| Crop view | Face (1.5× box) is the main view; wide (3×) is reported in the appendix (RQ1 Part B) | Face better for every CLIP method (zero-shot ViT: 0.554 vs 0.479, Δ −7.5 [−11.5, −3.2]) |
| Zero-shot prompts | RN50: `context_templates`; ViT-B/16: `talking_neutral+expanded+context` (`CHOSEN_RECIPE` in `clip_zeroshot.py`) | Rule fixed before running: best validation macro-F1 on the face view, keep "original" unless +0.01 |
| Tip-Adapter K | 1, 4, 8, 16, 32 (10 support draws each, ≤ 2 faces per founder per class) and all (one class-balanced cache) | Plan (K = 32/all added 18 Nov) |
| Tip-Adapter α, β | One pair per backbone × view × normalisation × K: `data/predictions/phase2/tip_selected.csv` (ViT face, no normalisation: α = 0.01 at every K) | Grid on validation, mean over the 10 draws |
| Identity normalisation (extension) | Subtract the founder's mean CLIP feature, computed from their **unlabelled** faces; controls: random other founder's mean, global mean | Plan (agreed 18 Nov) |
| Linear probe | L2 logistic regression with class weights on the same K draws; λ and zero-shot weight w per K, as saved in `data/predictions/phase2/preds_linear_probe_*.csv` (`lam`, `w_zeroshot`) | Grid on validation |
| EmoNet | 8-class model, 8 → 4 class map, crop scale 1.5 | Crop-scale grid on validation |
| Calibration | Per-class correction of the log-probabilities (`calibrate.py`) | Chosen on support faces only |
| **Downstream model (for RQ2)** | **Combined model** (`fusion.py`, settings in `data/predictions/fusion_selected.json`): linear probe (ViT-B/16, face + wide features, identity-normalised, mirror-augmented, λ = 1) + zero-shot ViT-B/16 face + EmoNet, stacked by a logistic regression (λ = 0.01) with a per-class bias | Founder-grouped CV on support only (CV 0.615); validation checked once afterwards (0.627) |

**Validation results at these settings** (macro-F1 [95% CI]; Δ vs zero-shot ViT-B/16 face in F1 points)

| Method (face view) | Macro-F1 | Δ vs zero-shot ViT |
|---|---|---|
| Zero-shot ViT-B/16 | 0.554 [0.477, 0.605] | — |
| Tip-Adapter ViT-B/16, any K | 0.554 | +0.0 (cache switched off: α = 0.01) |
| Tip-Adapter ViT-B/16 + identity normalisation, K = all | 0.559 [0.485, 0.607] | +0.5 [−0.6, +1.9] |
| Linear probe ViT-B/16 + identity normalisation, K = all | 0.529 [0.463, 0.580] | −2.5 [−7.6, +2.7] |
| EmoNet | 0.515 [0.441, 0.566] | −3.9 [−11.8, +3.0] |
| Zero-shot ViT-B/16 + EmoNet, calibrated | 0.626 [0.565, 0.672] | +7.2 [+0.2, +14.1] |
| **Combined model (downstream)** | **0.627 [0.559, 0.680]** | **+7.3 [+1.2, +13.0]** |

These validation numbers involve choices made on validation, so they are optimistic; the combined
model is the exception (chosen on support only). Differences under ~0.02 are noise
(47 negative and 54 surprised validation faces).

**Phase 3 protocol (test, run once)**
1. Produce test predictions for every method above at the frozen settings, in the shared format
   (support = the 748 support faces; nothing refitted on validation or test).
2. Alissa runs `evaluate.py --split test_random test_targeted` once on all of them; the random
   (Round 1, 186 faces) and targeted (620 faces) sets are reported in separate tables, with CIs.
3. Cecilia: K-curve plot, ablation tables, extension vs its controls, probe vs Tip-Adapter.
4. The downstream model's scores for all founder faces (`data/predictions/fusion_selected.csv`,
   already computed) go to Alissa for RQ2 (Step 8).

**Deviations from the proposal** (one sentence each in the paper)
- Tip-Adapter K extended to 32 and all (18 Nov).
- Class-balanced Tip-Adapter cache: without it K = all predicts only "neutral" (identical to the paper for K = 1–32).
- Wider α/β grid than the paper's defaults (faces all look alike to CLIP).
- Prompts tuned on validation founders (allowed by Step 7.1).
- Added: identity normalisation + 2 controls, linear probe, calibration, combined model chosen by founder-grouped CV on support; face vs wide crop.
- After the GATE (20 Nov), tried and rejected: ViT-L/14 backbone. Rule fixed before the results: adopt only if the combined model's support CV beats 0.615 by > 0.01. Result 0.618 (validation 0.624 vs 0.627), so not adopted; reported in the appendix.
- After the GATE (20 Nov), proposed, team to decide: the frozen combined model refitted on support + validation (`fusion_refit.py`, same settings, nothing re-selected), reported on test next to the frozen model and possibly used for RQ2.
- After the GATE (26 Nov), pre-registered: Phase 4 extension (below). All test results from it are labelled **post-GATE** in the paper.

### Phase 4 — post-GATE extension (pre-registration) — written 26 Nov 2026, before any Phase 4 model was run

**Owner:** Alissa (takes over the extension from Cecilia, 26 Nov). **Status: plan only.** Every
choice below is fixed before running anything. All selection uses support + validation founders only;
the test sets are run **once**, after the selected settings are filled into the "Selected settings"
table at the end of this section and committed. Any later change goes under "Phase 4 deviations".

**Why.** The GATE results showed that Tip-Adapter's memory does nothing (raw: validation sets α = 0.01;
founder-normalised: larger α, but < 1% of test predictions change). Phase 4 tests two explanations and
one fix each, plus one temporal add-on:
1. **Identity dominates CLIP similarity**, so nearest stored faces are the same *person*, not the same
   expression → remove identity *directions* (works on one face of a new person, no grouping at test time).
2. **The memory's votes are on the wrong scale** (`exp(−β(1 − cos))` is near-constant when cosines are
   all ≈ 0 or all ≈ 0.85) → rescale the votes so they can count.
3. **Expressions persist within a shot** → smooth predictions over a founder's nearby faces.

**Disclosure of what was looked at before writing this plan** (26 Nov, support + validation only):
- a 1-nearest-neighbour diagnostic (raw, founder-normalised, identity-direction removal at k = 4–44, PCA
  and random-direction controls): validation faces whose nearest support face has the same expression,
  44% raw, 57% founder-normalised, 57–58% identity removal at k ≥ 16, 49–51% PCA, 44–45% random;
- average cosine and per-query cosine spread for those variants;
- the zero-shot logit scale on **support** faces (top-1 minus top-2 median 0.58, top-1 minus bottom 2.65),
  used only to size the α grid;
- shot statistics: median 2 crops per founder per shot; 77–79% of labelled validation/test faces have a
  shot-mate; no shot holds two labelled faces.

No macro-F1 or other outcome of any Phase 4 *model* had been computed on validation or test.

**Fixed inputs.** ViT-B/16, face view, no mirroring (`data/features/clip_ViT-B-16_face.npy`); frozen
zero-shot prompts (`CHOSEN_RECIPE`); support pool, K values, the 10 support draws (seeds 0–9, ≤ 2 faces per
founder per class) and class-balanced cache values exactly as at the GATE (`clip_tip_adapter.py`); probe
fitter and its λ / zero-shot-weight grids as at the GATE (`linear_probe.py`). RN50 and the wide view are
out of scope.

#### 4.1 Feature variants (B2.14) — `identity_norm.py`, new modes

All directions are fitted on the **unlabelled faces of the 45 support founders only** (no expression
labels; validation and test founders never used for fitting).

| Variant | Operation (then re-normalise each feature to length 1) |
|---|---|
| `none` | raw features (reference) |
| `founder` | the GATE method: subtract the founder's mean of their unlabelled faces |
| **`subspace` (ours)** | centre the 45 support-founder means, take the top-k right singular vectors U_k (SVD), and remove them: `f − U_k U_kᵀ f` |
| `pca` (control) | remove the top-k principal directions of all support-founder unlabelled faces (variance, not identity) |
| `randdir` (control) | remove k random orthonormal directions; 5 seeds (0–4), results averaged |

- **k ∈ {4, 8, 16, 24, 32, 44}** (44 = all between-founder directions; k = 0 is `none`).
- **Re-centring ∈ {off, on}:** "on" additionally subtracts the mean of the transformed support-founder
  unlabelled faces, then re-normalises (removing directions raises all cosines to ≈ 0.8–0.85).
- The same transform is applied to every face (support keys, queries, probe inputs).
- **Selection of k and re-centring:** per method (probe, probe + zero-shot, Tip-Adapter), the pair with
  the best validation macro-F1 at **K = all**; that pair is then used at every K. The two controls use
  the **same** k and re-centring (matched); their full validation k-curves are reported as well.
- **Secondary (zero-shot only):** the same `subspace` transform applied to the image **and** text
  features; k and re-centring chosen on validation. Reported as a secondary result.

#### 4.2 Memory rescaling (B2.15) — Tip-Adapter vote options

Score = zero-shot logits (unchanged, 100 · cos with the frozen prompts) + α · (weights · class-balanced values).

| Option | Weights over the stored faces | Grid |
|---|---|---|
| `exp` (GATE) | `exp(−β(1 − cos))` | GATE α and β grids |
| **`zsoftmax`** | standardise each query's cosines to the stored faces (subtract their mean, divide by their SD), keep the top-m, softmax with temperature τ | α ∈ {0.25, 0.5, 1, 2, 4, 8}; τ ∈ {0.5, 1, 2, 4, 8}; m ∈ {1, 5, 20, all} |

- Run for feature variants `none`, `founder`, and `subspace` / `pca` / `randdir` (each at the selected k).
- α/β (or α/τ/m) chosen per variant × K on validation, by mean macro-F1 over the 10 draws (as at the GATE).
- If a chosen value sits on the edge of its grid, the grid is extended **once** in that direction and the
  extension is recorded under deviations.
- **"Gate opens" measure:** share of predictions that differ from zero-shot, reported with every result.

#### 4.3 Shot smoothing (B2.12)

- **Models:** zero-shot ViT-B/16; probe + zero-shot + founder normalisation, K = all, at its GATE settings
  (re-derived with the GATE selection rule; must reproduce the committed validation and test tables); the
  combined model (`fusion_selected.csv`) if it arrives before the test run.
- **Neighbours:** faces of the same founder in the same pitch (any crop, labelled or not).
- **Windows:** same shot (`shot_id`); or |Δt| ≤ 1, 2, 4 s (`t_episode`).
- **Weighting:** the face itself counts w_self ∈ {1, 2, 4}, each neighbour 1; class probabilities averaged.
- **Rule fixed in advance:** smoothing is adopted for a model only if its best validation option beats
  no smoothing by **> 0.01 macro-F1**; otherwise "no gain" is reported. Also reported: the `talking` subgroup.

#### 4.4 What is reported, and the claim rules

- **Validation:** k-sweep figure (ours vs both controls; probe, probe + zero-shot, Tip-Adapter); vote-option
  comparison with the share of predictions changed; smoothing grid.
- **Mechanism (B2.5, `identity_diagnostic.py`, support + validation only):** pairwise cosines by
  same/different founder × expression, nearest-neighbour same-person and same-expression rates, vote
  accuracy (accuracy and macro-F1), η² for founder vs expression (with a permutation baseline and
  expression-within-founder), for every feature variant above. Descriptive; selects nothing.
- **Test (once):** every selected configuration plus its matched controls, `evaluate.py --split test_random
  test_targeted`, founder-bootstrap 95% CIs, Δ vs raw, labelled post-GATE.
- **Claim rules:** "helps" only if Δ vs raw > 0 on **both** test sets **and** the method beats **both**
  matched controls on both; "significant" only if the founder-bootstrap CI of Δ vs raw excludes 0.
  "The memory works" only if Tip-Adapter changes ≥ 5% of test predictions **and** beats zero-shot on both
  test sets. Otherwise the result is reported as an informative null, with the mechanism table.
- **Not in scope:** rebuilding or re-selecting the combined model; using Phase 4 results for RQ2.

#### Selected settings (filled in from validation, committed before the test run)

| Item | Selected | Validation macro-F1 |
|---|---|---|
| Probe: k, re-centring | k = 44, off | 0.516 |
| Probe + zero-shot: k, re-centring | k = 8, on | 0.587 |
| Tip-Adapter: k, re-centring, vote option | k = 8, on, `zsoftmax` | 0.578 |
| Zero-shot (secondary): k, re-centring | k = 4, off | 0.596 |
| Shot smoothing: window, w_self, adopted? | zero-shot: same shot, w_self 2, adopted · probe + zero-shot + founder (λ 0.1, w 0.75): ±1 s, w_self 2, adopted (+0.011) · combined: ±1 s, w_self 4, adopted | 0.554 → 0.578 · 0.578 → 0.589 · 0.623 → 0.658 |

**Frozen 26 Nov, before any Phase 4 test score.** Per-K hyperparameters (λ, w; α, τ, m) are the
validation selections in `results/tables/phase4/subspace_Kcurve_validation.csv` and
`memory_validation_none_founder.csv`; `scripts/phase4_test.py` re-derives them with the GATE rule and stops
unless they reproduce those tables exactly. Test protocol: one run of `phase4_test.py --confirm` (identity
directions, matched controls, new memory voting, zero-shot projection) and one run of
`shot_smoothing.py --test --confirm`; scored with `evaluate.py` on both test sets; claims judged by the
rules in 4.4. As an integrity check the raw and founder probe runs must reproduce the published GATE test
tables.

**Phase 4 deviations** (each recorded when it happened)
1. *26 Nov, input file (before any selection was used).* The feature file at
   `data/features/clip_ViT-B-16_face.npy` on Alissa's laptop was a local recompute (float noise, row
   cosine ≥ 0.9999 with the team's file) that flipped near-ties in the GATE α/β selection. It was replaced
   by the team's GATE file (sha1 `219529bc…`); with it the GATE validation selection reproduces exactly
   (zero-shot 0.554; founder-normalised α/β at every K identical to `preds_tip_adapter_test.csv`). The
   recompute is kept in `data/features/local_recompute_2026-11-22/`. No grid or rule changed.
2. *26 Nov, 4.2 grid edge rule.* The first `zsoftmax` run selected the low edges (α = 0.25, τ = 0.5) for
   most settings, so both grids were extended once downwards as pre-registered: α adds {0.0625, 0.125},
   τ adds {0.125, 0.25}. Some selections remain on the new α edge; no further extension. The GATE `exp`
   grid is unchanged (it is the reproduction reference; its low edge α = 0.01 already means "memory off").
   With m = 1 the temperature τ has no effect, so τ is not flagged as an edge there.
3. *26 Nov, combined-model file (4.3).* Two versions of the frozen combined model's predictions exist,
   both from 19 Nov: **13:26** (sha1 `adc14f25…`; validation 0.623, test 0.597 / 0.651) and **14:13** (sha1
   `54402ad4…`; validation 0.627 = the GATE table and `fusion_selected.json`; test 0.619 / 0.669). The
   published headline test table, RQ2 (per-pitch features identical) and the face grids all used the
   **13:26** file, so it is the reference for the paper and is now `data/predictions/fusion_selected.csv`
   (14:13 kept as `fusion_selected_2026-11-19_1413.csv`; the refit file from 20 Nov is a third model,
   trained on validation, and is not used). Smoothing was first selected on the 14:13 file and then
   re-selected on the 13:26 file, both on validation only; the selection table holds the 13:26 result. The
   test scores of the unsmoothed files were computed only to identify the scored version. **To do:** the
   GATE table's combined-model validation figure (0.627) belongs to the 14:13 run; the paper should quote
   0.623 or explain the two runs (settings file for 13:26 not available; ask Cecilia whether they differ).

4. *26 Nov, smoothing test run.* The first `shot_smoothing.py --test --confirm` stopped with an error before
   scoring anything (the saved window "1" was read as text). Fixed the parsing only. The script was then
   re-executed twice to add `evaluate.py` founder-bootstrap CIs and fix a table label; the predictions are
   deterministic and the point estimates are identical to the first complete run. No setting changed.

#### Phase 4 test results (26 Nov, single run; post-GATE)

Integrity: all frozen validation selections reproduced before predicting; the 48 raw / founder probe and
probe + zero-shot runs reproduce the published GATE test tables exactly; zero-shot and the combined
model's unsmoothed scores reproduce too. Full tables: `results/tables/phase4/test/summary.md` and
`results/tables/phase4/smoothing_test.md`.

| Pre-registered claim (4.4), at the selection point | Random test | Targeted test | Verdict |
|---|---|---|---|
| Probe, identity directions k = 44 vs raw (K = all) | 0.379 vs 0.580 (Δ −20.1 [−29.9, −9.8]) | 0.410 vs 0.531 (Δ −12.1) | **Fails**: hurts |
| Probe + zero-shot, k = 8 re-centred vs raw (K = all) | 0.585 vs 0.605 | 0.586 vs 0.605 | **Fails** |
| Tip-Adapter, k = 8 re-centred, `zsoftmax` vs raw (K = all) | 0.559 vs 0.536 (Δ +2.3 [−2.4, +7.1]) | 0.577 vs 0.578 | **Fails** (PCA 0.575 / 0.589 and random 0.568 / 0.585 are higher) |
| "The memory works" (≥ 5% changed and beats zero-shot) | 4.8% changed; 0.559 < 0.562 | 5.5% changed; 0.577 < 0.589 | **Fails** |
| Zero-shot, image + text projected, k = 4 (secondary) | 0.582 vs 0.562 (Δ +2.0 [−2.5, +7.4]) | 0.593 vs 0.589 | **Fails** (PCA 0.585 / 0.612 is higher) |
| Smoothing, combined model (±1 s, self ×4) | 0.572 vs 0.597 (Δ −2.6 [−8.8, +1.6]) | 0.653 vs 0.651 (Δ +0.2 [−1.5, +1.5]) | **Not confirmed** |
| Smoothing, zero-shot (same shot, self ×2) | 0.574 vs 0.562 (Δ +1.2 [−1.9, +4.0]) | 0.592 vs 0.589 (Δ +0.3) | Same direction on both; not significant |
| Smoothing, probe + zero-shot + founder (±1 s, self ×2) | 0.576 vs 0.615 (Δ −3.9) | 0.634 vs 0.630 | **Not confirmed** |

**Reading:** an informative null. The mechanism is real (identity explains 65% of CLIP face-feature variance,
expression 2%; the memory's neighbours are the same person 99% of the time), but none of the three fixes
improves test macro-F1 beyond what matched controls do; the validation gains (+1 to +4 points) were within
selection noise. Report as post-GATE, with the diagnostic as the main contribution of Phase 4.

### Post-GATE analyses (deep dive B2.6, B2.7, B2.9) — 27 Nov 2026

Analyses only: no setting is chosen and no new test score is produced. B2.6 (feature map, support faces)
and B2.9 (human vs model, frozen predictions) are descriptive and need no prediction.

**B2.7 — does identity normalisation reduce leakage? Written before running.**
`leakage_check.py` gains `--norm none|founder|random|global` (normalisation as in `linear_probe.py`:
normalise, then standardise; for Tip-Adapter only the cache comparison is normalised, zero-shot stays raw).
Same 1,248 support + validation faces, person-disjoint vs random split, 10 seeds; test never used.
- **Primary:** linear probe, λ = 0.1 (as in the existing leakage table), K = 16 and K = all.
  Inflation = random-split − person-disjoint macro-F1, paired by seed.
- **Prediction:** inflation is smaller with `founder` than with `none`, at both K. Counted as supported at
  a K if the per-seed difference (founder − none inflation) has a 95% t-interval over the 10 seeds below 0.
- **Controls:** `global` and `random` should not reduce inflation (they do not remove the founder's own
  identity). If they reduce it as much as `founder`, the reduction is not about identity.
- **Secondary:** Tip-Adapter at the GATE-selected α/β per normalisation and K (reproduced in
  `results/tables/phase4/memory_validation_none_founder.csv`; `none` and `founder` only). With `none` the
  GATE switched the memory off (α = 0.01), so its inflation is expected to be ~0 by construction; the old
  fixed α = 1, β = 5.5 rows are kept for continuity.
- **Check first:** `--norm none` must reproduce the existing leakage table (`leakage/ViT-B-16_face_K*_a1_b5.5`).

**B2.7 results (27 Nov).** Check: the probe rows reproduce the existing table exactly (every seed). The
Tip-Adapter rows did not: the existing table was made on 19 Nov with the **original** prompts, before the
prompt recipe was frozen (Tip K = all person-disjoint 0.310 with the original prompts, reproduced exactly;
0.337 with the frozen prompts). All runs now use the frozen prompts, so the Tip-Adapter leakage rows change
(K = all inflation +8.1 → +6.5; K = 16 +0.2 → −0.1); the paper's leakage table should use the new rows.
Full tables: `results/tables/leakage_norm.md`.

| Linear probe (primary) | none | founder | global | random founder | founder − none [95% t-CI, 10 seeds] | Verdict |
|---|---|---|---|---|---|---|
| K = 16 inflation | +4.1 | −1.8 | +4.9 | +4.6 | −5.9 [−9.5, −2.4] | **Supported** |
| K = all inflation | +8.9 | +2.7 | +9.1 | +8.0 | −6.3 [−8.5, −4.0] | **Supported** |

Controls do not reduce inflation (global +0.8 / +0.2; random founder +0.5 / −0.9 [−1.6, −0.3], a sevenfold
smaller effect), so the reduction is specific to removing the founder's own identity. Secondary: at the
GATE α/β, Tip-Adapter shows no inflation with or without normalisation (−1.4 / −1.1 at K = 16), as expected:
raw memory is switched off, and the small negative value is the split-composition offset (zero-shot scores a
different 500 faces in the random split). At the untuned α = 1, β = 5.5, both founder and global centring
reduce Tip-Adapter's K = all inflation (−4.6 / −4.0), so that row says nothing specific about identity.

### Step 8 — Funding analysis (RQ2, exploratory)
1. **Before scoring anything:** record D1 (window) and the exact feature list and covariates
   (pre-registration note in this file).
2. Score all confirmed founder faces in `presentation` and `presentation + qa`.
3. Aggregate **per shot → per founder → per pitch** (means/proportions only — never frame
   counts), so long close-ups don't dominate. Minimum data rule per founder (e.g. ≥ 10 shots);
   record screen time as a diagnostic, not a predictor.
4. Models: M0 small business baseline (e.g. log ask amount, equity offered, team size —
   valuation is redundant with ask/equity; industry has too many levels for n = 56; consider
   `Pitchers Gender` as a confounder of smiling) → M1 (+ mean smile) → M2 (+ 1–2 prespecified
   expression features). Regularised logistic regression, season-aware CV; ROC-AUC, PR-AUC,
   Brier, with CIs. Outcomes: `Got Deal` and "≥ 1 offer" (`deal` + `offer_declined`).
5. Report as exploratory (n = 56, unless D2 expands it); no causal claims.

### RQ2 analysis plan (pre-registration) — written 20 Nov 2026, before any funding result

Drafted for Alissa (owner) while she was away; **the team must confirm it before RQ2 is run on
real scores.** At the time of writing nobody has looked at any relationship between expressions
(or business covariates) and outcomes; only column names, missing values and season counts were
checked. Any later change to this plan is listed under "Deviations" with its reason.
Code: `scripts/rq2.py` (tested only with placeholder scores **and shuffled outcomes**).

| Item | Decision |
|---|---|
| Unit of analysis | Pitch, n = 56 (D2). |
| Scoring model | The frozen downstream model chosen at the GATE, face view; one probability per class per face. |
| Faces used | Founder faces (`founder_faces.parquet`) with `good_quality`; the 748 labelled **support** faces are left out (the model was fitted on them). |
| Window (D1) | Primary: `presentation` + `qa`. Robustness: `presentation` only. `post_decision` faces are never used. |
| Aggregation | Face → shot (mean class probabilities over the faces in a shot) → founder (mean over shots) → pitch (mean over founders). Shots, not frames, so long close-ups do not dominate. |
| Minimum data | A founder needs ≥ 10 distinct shots in the window; a pitch needs ≥ 1 such founder. Primary window: all 90 founders qualify (min 15 shots). Presentation-only: founders below 10 shots are dropped; pitches left without a founder are dropped from that robustness run (count reported). Screen time (shots per founder) is reported as a diagnostic, never a predictor. |
| Outcomes | Primary: `Got Deal` (metadata; agrees with `onscreen_outcome` for all 56). Secondary: ≥ 1 offer (`onscreen_outcome` ∈ {`deal`, `offer_declined`}). |
| M0 business baseline | log(`Original Ask Amount`), `Original Offered Equity`, team size (`n_founders`), any female founder (`Pitchers Gender` ∈ {Female, Mixed Team}; a known confounder of smiling). Not used: valuation (redundant with ask and equity), industry (12 levels, too many for n = 56), average age (missing for 55 / 56), anything decided after the pitch. |
| M1 smile baseline | M0 + mean P(happy). |
| M2 multi-expression | M1 + mean P(surprised) + mean P(negative). Neutral is the reference category (the four probabilities sum to 1), so no extra features are tried. |
| Model | L2-regularised logistic regression, C = 1.0 fixed in advance (no tuning: too few pitches for nested CV); features standardised using the training folds only. |
| Cross-validation | Season-aware: leave one season out, seasons 8 and 9 merged (4 pitches each) → 5 folds (S4 16, S5 12, S6 8, S7 12, S8+9 8 pitches). Out-of-fold probabilities pooled over folds. |
| Metrics | ROC-AUC (primary), PR-AUC (average precision) with the outcome prevalence shown, Brier score. 95% CIs from 2,000 bootstrap samples of pitches on the pooled out-of-fold predictions; ΔAUC for M1 − M0 and M2 − M1 from the same (paired) samples. |
| Optional comparison | M2 with EmoNet-derived features instead of the frozen model (same feature definitions). |
| Support-founder caveat | 45 of 90 founders are support founders: the model has seen labelled faces of them. Their labelled faces are left out (above) and the caveat is stated in the paper. |
| Reporting | One table (M0 / M1 / M2 × the two outcomes, primary window), labelled exploratory (n = 56); robustness rows in the appendix. No causal claims; no claim of reliable predictive improvement unless the ΔAUC CI excludes 0, and even then described as exploratory. |

**Deviations:** none yet.

### After Step 8
- Report: method, data pipeline (this file + walkthrough), results, limitations (perceived vs
  felt emotion, TV editing, identity leakage, licences, ethics).
- Presentation slides; replace the placeholder `README.md` and `main.py` with a real project
  overview and run instructions.

---

## 4. Decisions log
| Date | Decision |
|---|---|
| 30 Oct | Face detection/ID: **InsightFace `buffalo_l`** (SCRFD + ArcFace) |
| 30 Oct | Founder ID via **Shark gallery** + per-pitch clustering + manual review |
| 30 Oct | Add **shot detection** step (`shot_id`) for sampling, smoothing and leakage analysis |
| 30 Oct | Four boundary timestamps per pitch; `presentation_end` defined by first Shark line, not window length |
| 30 Oct | `onscreen_outcome` split into `deal` / `offer_declined` / `no_offer`, not copied from `Got Deal` |
| 30 Oct | `pitch_idx` dropped — air order derived from `pitch_start` |
| 31 Oct | Final sample: 14 episodes / 56 pitches (S09E01, S09E02 dropped; S09E04 added) |
| 31 Oct | `notes` was a team-internal column; removed from the public CSV on 27 Nov |
| 2 Nov | Run Steps 2–8 locally on the M4 Pro, not on an Azure VM (footage must not be uploaded; compute is light) — reconfirmed 3 Nov |
| 2 Nov | Frames are taken with ffmpeg `select` (first frame ≥ each whole second), not `fps=1`, because `fps=1` shifted frames by ~0.5 s against the shot cuts; shot lookup uses t + 0.025 s |
| 3 Nov | Face quality thresholds: height ≥ 60 px, blur ≥ 10, det_score ≥ 0.7 (blur 60 discarded sharp but dark faces) |
| 3 Nov | Face detection run with `--threads 4` at `nice 10` to keep the laptop cool (no slowdown observed) |
| 3 Nov | Founder ID step 4.1: cluster per pitch then across pitches; Shark names suggested from metadata presence columns, confirmed manually |
| 4 Nov | Shark flag thresholds: ≥ 0.25 shark, 0.15–0.25 uncertain (excluded), < 0.15 not shark; compared only with the pitch's panel |
| 4 Nov | Founder review merge suggestions: centroid similarity ≥ 0.5 = same person; 0.4–0.5 shown as "maybe" only |
| 4 Nov | Crop format: square 1.5× detector box, 320 px, shared by annotators and all models (EmoNet uses the centre 1/1.5) |
| 4 Nov | Splits fixed by whole pitch: support 45 / validation 18 / test 27 founders |
| 4 Nov | Round 1 = 7 crops per founder (630), all windows; labels add `other` (5) to see what the 4 classes miss |
| 5 Nov | Labels changed to six emotions (neutral, happy, surprised, angry, sad, fear) + uncertain; `other` removed; labelling restarts (no labels had been kept) |
| 4 Nov | Founder review (4.4) complete: all rows confirmed as suggested, no further changes |
| 4 Nov | Leftover-face assignment (4.5): nearest reviewed person of the same pitch must be a founder; sim ≥ 0.30 (good faces) / ≥ 0.40 (low quality, flagged) — chosen by user from borderline sheets |
| 4 Nov | `n_founders` corrected after founder review: IceShaker (#722) 1 → 5, Acton (#497) 2 → 1. Merge hints confirmed by user: all "same person" pairs + ValPark 307/308 merged; IceShaker 412/413 and BagBowl 87/88 are different people |
| 16 Nov | D4: use four modelling classes: neutral, happy, surprised, and negative (angry + sad + fear). Keep six-class source labels and exclude uncertain. Derived Rounds 1–6 manifests are in `annotations/four_class/`; Round 7 positive-only fear search is excluded from the main dataset. |
| 18 Nov | Extend the Tip-Adapter support-size curve beyond the proposal's K = 1, 4, 8, 16 to **K = 32 and K = all**, so the 748-face support pool is used rather than ≤ 64 faces. K = 1–32 keep ≤ 2 faces per founder per class (rare classes may saturate below 32; report actual counts). K = all uses the whole support pool with no founder cap, as one deterministic cache. The proposal's few-shot results stay the primary RQ1 answer; K = 32/all are reported as an extension. Validation and test sets unchanged. |
| 18 Nov | Team agreed the method extension as final: identity-normalised Tip-Adapter (subtract each founder's mean CLIP feature, means from that founder's unlabelled faces only), with random-other-founder-mean and global-mean controls. |
| 18 Nov | D1: RQ2 predictor window is **presentation + Q&A** (primary); presentation-only is the robustness check. |
| 18 Nov | D2: no Dataset B. RQ2 is scoped to the **56 pitches** as an exploratory analysis; the report states the change from the proposal's 200–500. |
| 26 Nov | Alissa takes over the method extension. Phase 4 (identity-direction removal + controls, memory rescaling, shot smoothing) pre-registered in Step 7 before any Phase 4 model was run; its test results are post-GATE. |
