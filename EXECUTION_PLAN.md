# Execution Plan

Working plan for the data pipeline and experiments in
[`Pitch_Affect_Funding_Revised_Proposal.md`](Pitch_Affect_Funding_Revised_Proposal.md).
Read the proposal first; this file records **what has been done, decisions made since, and
what to do next**. Update the status section at the end of every session.

_Last updated: 3 November 2026 (branch `jan-data-prep`)_

---

## 1. Current status

| Step | Status |
|---|---|
| 0. Contact sheets for locating pitches | ✅ Done (`scripts/contact_sheets.py`) |
| 1. Pitch boundary annotation + validation | ✅ Done — 56 pitches in `annotations/pitches.csv` |
| 2. Frame extraction + shot detection | ✅ Done — 29,914 frames, 13,935 shots (`scripts/extract_frames.py`); **user check of boundary sheet pending** |
| 3. Face detection + embeddings | ✅ Done — 46,051 faces in 95% of frames; 36,591 (79%) good quality (`scripts/detect_faces.py`) |
| 4. Shark gallery + founder identification (Gate A) | 🔄 4.1 ✅ · 4.2 ✅ · 4.3 ✅ review sheets (`scripts/founder_review.py`) · **4.4 user review of `annotations/founders.csv`** |
| 5. Sample crops + person-disjoint splits | ⏳ |
| 6. Expression labelling (Gate B) | ⏳ manual |
| 7. CV experiments — RQ1 | ⏳ |
| 8. Funding analysis — RQ2 | ⏳ |

**Uncommitted work:** `annotations/`, `scripts/`, `pyproject.toml`, `uv.lock`,
this file. Nothing has been committed yet — commit only when the user asks.

### Open housekeeping items
- [ ] **CATEapp (S04E02, #166):** confirm `presentation_end` (`00:32:40`) is the first Shark
      line rather than a deliberately extended point. Fix the timestamp if not.
- [ ] Decide whether to keep `annotations/pitches_annotated.csv` (original Excel export) and
      `annotations/pitches.xlsx` (stale *empty* template) or delete them before committing.
- [ ] `data/contact_sheets/` still contains sheets for S09E01/S09E02 (videos removed) and none
      for S09E04. Regenerate with `uv run scripts/contact_sheets.py S09E04` if needed; sheets can
      be deleted once annotation is final.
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
  the user's download). Join key: `Pitch Number` ↔ `dataset_pitch_number`.
- **Pitch annotations:** `annotations/pitches.csv` — 56 rows, 4 per episode,
  ~87 founders (29 solo, 23 pairs, 4 trios). Outcomes: 29 `deal`, 5 `offer_declined`,
  22 `no_offer`; all agree with the dataset's `Got Deal`.

### `pitches.csv` columns
| Column | Meaning |
|---|---|
| `episode_id` | `SxxEyy`, matches the video file name |
| `dataset_pitch_number` | Unique pitch ID, join key to metadata |
| `company` | Dataset `Startup Name` |
| `n_founders` | People pitching in the Tank (manually verified; dataset's `Multiple Entrepreneurs` was wrong for 7 pitches) |
| `pitch_start` | Founder first appears in the Tank (backstory excluded) |
| `presentation_end` | First Shark line spoken to the founder |
| `first_decision` | First concrete Shark offer or first "I'm out" |
| `pitch_end` | Founder leaves the Tank (exit interview excluded) |
| `onscreen_outcome` | `deal` / `offer_declined` / `no_offer` |
| `notes` | **Team-internal. Do not edit, analyse or comment on.** |

Times are `HH:MM:SS` text, whole seconds; validated: ordered, non-overlapping, within video length.
Rows are in dataset order; on-air order = sort by `pitch_start`.

### Analysis windows
| Window | Range | Used for |
|---|---|---|
| `presentation` | `pitch_start` → `presentation_end` | **Primary RQ2 predictor window**; CV |
| `qa` | `presentation_end` → `first_decision` | RQ2 robustness (pre-decision window = presentation + qa); CV |
| `post_decision` | `first_decision` → `pitch_end` | **CV only — never used for funding prediction** |

Median lengths: presentation 108 s, Q&A 196 s, whole pitch ~9 min.

### Engineering conventions
- Python 3.14, dependencies via `uv add`; run scripts with `uv run scripts/<name>.py`.
- Scripts live in `scripts/`; paths resolved relative to repo root (`ROOT = Path(__file__).resolve().parent.parent`).
- Everything under `data/` is git-ignored (copyrighted footage and derivatives). Small manual
  annotations and code go in git.
- Scripts must be deterministic and re-runnable per pitch/episode; never overwrite manual
  annotations (see guard in `scripts/prefill_pitches.py`).
- Disk: ~37 GB free as of 2 Nov 2026 — check before large outputs.

---

## 3. Next steps in detail

### Step 2 — Frame extraction and shot detection ✅
**Result (2 Nov):** 56/56 pitches, 29,914 frames (= durations exactly), 2.3 GB; 13,935 shots,
median shot 1.9 s per pitch (range 1.4–2.2 s; longest 15 s). Shark Tank cuts faster than the
2–5 s assumed; spot checks confirm the cuts are real, not over-segmentation. 128 shots are
shorter than the 1 s frame spacing and contain no frame.
**Still to do:** user scans `data/qc/window_boundaries.jpg` (`pitch_start` frames show the founder in the Tank).

**Script:** `scripts/extract_frames.py` · **New deps:** `scenedetect`, `pandas`, `pyarrow`

1. For each row in `pitches.csv`, extract frames with ffmpeg at **1 fps** from `pitch_start`
   to `pitch_end`, **full 720p** JPEG (high quality, `-q:v 2`).
   - Output: `data/frames/<episode_id>/<episode_id>_<dataset_pitch_number>_t<seconds:06d>.jpg`
     where `seconds` = time in the episode.
   - Expected ~30k frames, ~3–4 GB.
2. Assign each frame a `window` (`presentation` / `qa` / `post_decision`) from the timestamps.
3. Shot detection with **PySceneDetect** (`AdaptiveDetector`) at full frame rate over each
   pitch segment; assign `shot_id` (unique across dataset) to each frame by time.
4. Write manifest `data/frames/frames.parquet`:
   `frame_id, episode_id, dataset_pitch_number, t_episode, t_pitch, window, shot_id, path`.
5. Run pitches in parallel (~4 workers); target 30–60 min total.

**Checks / acceptance:**
- Frames per pitch = pitch duration in seconds (±1).
- Boundary contact sheet (`data/qc/window_boundaries.jpg`): first and last frame of each window
  for every pitch → user scans that `pitch_start` frames show the founder in the Tank.
- Shot stats per pitch (count, median length; expect cuts every ~2–5 s). Flag outliers.

### Step 3 — Face detection and embeddings
**Script:** `scripts/detect_faces.py` · **New deps:** `insightface`, `onnxruntime`, `opencv-python`

1. Run **InsightFace `buffalo_l`** (SCRFD detector + ArcFace embeddings) on every frame;
   CPU/CoreML via onnxruntime on the M4 Pro.
2. Per face record: `face_id, frame_id, bbox, det_score, landmarks (5 pts), face_height_px,
   blur (Laplacian variance), embedding (512-d)`.
3. Quality flags, not deletion: `too_small`, `blurry`, `low_score`.
   **Final thresholds (3 Nov, from `data/qc/face_quality.jpg` on S04E01):** face height ≥ **60 px**,
   blur ≥ **10**, det_score ≥ **0.7**. Faces ≥ 60 px are readable (50–60 px soft). The Laplacian
   blur score mainly tracks darkness/background, not focus — large faces with blur < 20 are dark
   but sharp — so it is only a safety net. det_score < 0.7 is almost all out-of-focus/background
   faces. Head pose (profile views) is not flagged; handle via a `face turned` tag when labelling.
   **Result (3 Nov):** 14/14 episodes, 46,051 faces in 28,423/29,914 frames (95%); 36,591 good
   quality (79%; per episode 71–84%) across 12,641 shots; per pitch min 330 / median 659 good
   faces (includes Sharks). Good faces by window: presentation 6,250, Q&A 13,399, post-decision
   16,942. Ran with `--threads 4` at `nice 10` (~2–4 min per episode on the M4 Pro).
4. Output `data/faces/faces.parquet` (+ embeddings as `.npy` if Parquet is unwieldy).

Licence note for report: InsightFace pretrained models are non-commercial research use only.

### Step 4 — Shark gallery and founder identification (Gate A)
**4.1 result (3 Nov):** two-stage average-linkage clustering (per pitch, cosine distance 0.6,
min 5 faces → 425 pitch clusters; then centroids across pitches, distance 0.5 → 139 global
clusters). 10 clusters span ≥ 2 pitches = 20,114 faces (55% of good faces): the 6 regular
Sharks and 3 guests (Carter, Kutcher, Rodriguez) each match the metadata's per-pitch presence
exactly (Jaccard 1.0); Mark and Kevin tie (on every panel) and need a manual label; cluster 17
(32 faces, back/side views) is unresolved. Guest presence is taken per episode, since
`Guest Name` is only filled on pitches the guest invested in.

**4.2 result (4 Nov):** gallery = mean of core faces (similarity ≥ 0.5 to own cluster mean;
98–100% of each cluster) per label → `data/faces/shark_gallery.npz`. Each face is compared only
with that pitch's panel. Thresholds: shark ≥ **0.25**, uncertain 0.15–0.25 (excluded from founder
data), not_shark < 0.15 — chosen from a borderline sheet (Shark-cluster faces p1 = 0.51; faces
in other clusters p99 = 0.21). Output `data/faces/identity.parquet`. All faces: 24,786 shark,
1,547 uncertain, 19,686 not_shark, 32 ignore; good faces: 20,335 / 785 / 15,439 / 32.
100% of labelled Shark-cluster faces come out as shark. Founder-absorption check
(`data/qc/pitch_person_check.csv`): 55/56 pitches have ≥ n_founders non-Shark person clusters;
**Acton (S07E01, #497)** has 1 of 2 — the second person (red shirt, helmet) appears only in wide
shots with small faces, not absorbed into a Shark cluster. Resolve in the 4.4 review.

**4.3 result (4 Nov):** per-pitch clusters of good non-Shark faces → 128 person clusters over
56 pitches (15,166 faces; 273 good non-Shark faces are unclustered and will be assigned to the
nearest confirmed founder later). 29 pitches have exactly n_founders clusters. Suggestions:
clusters with centroid similarity ≥ 0.5 merged as one person (≥ 0.4 shown as "maybe" only —
a 0.41 pair was two different people, a 0.59 pair the same); persons ranked by face count, top
n_founders → founders 1..n, rest `other`. Sheets: `data/qc/founder_review/` (one per pitch,
air order); manual file `annotations/founders.csv` (edit `role`/`founder`, set `checked = y`).
1. Cluster all embeddings globally; render a contact sheet of the largest clusters.
   **User labels** which clusters are which Shark (Barbara, Mark, Lori, Robert, Daymond, Kevin,
   plus guests).
2. Build gallery = mean embedding(s) per Shark; flag faces with cosine similarity above threshold.
3. Per pitch, cluster the remaining good-quality faces; expected cluster count ≈ `n_founders`.
4. Render one review sheet per pitch (one row per cluster). **User confirms** founder clusters,
   merges/splits, marks non-founders (helpers, backstory people, audience).
5. Save `annotations/founders.csv` (manual, committed): `dataset_pitch_number, cluster_id,
   founder_id, role` and add `founder_id`/`is_shark` to faces.
6. **Gate A metric:** report the Shark/founder misassignment rate from the review and the
   minutes of manual review per pitch. Decide whether the pipeline scales (Dataset B).

### Step 5 — Crop sampling and splits
1. Assign **person-disjoint** train-support / validation / test splits over `founder_id`
   (keep co-founders of a pitch in the same split; fixed seed; balance outcomes and seasons).
2. Sample **1,200–2,000** founder crops (aligned crops from landmarks): ≤1–2 per `shot_id`,
   spread across founders, windows and seasons.
3. Write the labelling guide: classes **neutral, happy/smiling, surprised, angry** +
   `uncertain/unreadable`, with example images and rules (e.g. talking mouth ≠ surprise).

### Step 6 — Expression labelling (Gate B)
1. Simple labelling tool (one crop at a time, keyboard shortcuts) or Label Studio.
2. **Double-label ~200 stratified crops**; adjudicate; report Cohen's/Fleiss' kappa.
3. Keep a class only if enough examples across **enough different founders** to support
   K = 16 shots plus validation/test. Expect angry/surprised to be rare — decide with counts.
4. Output `annotations/expression_labels.csv` (committed).

### Step 7 — CV experiments (RQ1)
1. **Zero-shot CLIP** with prompt templates (tune templates on validation people only).
2. **Tip-Adapter** (official code) at K = 1, 4, 8, 16, multiple support draws from different
   founders; tune α/β on validation people only.
3. **EmoNet** (check weights, licence, Python 3.14 compatibility early); map to shared classes.
4. Metrics: macro-F1 (primary), per-class recall, confusion matrices, variability across draws.
5. Leakage demo: random frame split vs person-disjoint; error analysis (talking, pose, blur,
   wide shots, multiple founders).
6. Freeze the selected model before Step 8.

### Step 8 — Funding analysis (RQ2, exploratory)
1. Score all founder faces in `presentation` and `presentation + qa` windows.
2. Aggregate per founder, then per pitch (means/proportions only — never frame counts).
   Record founder screen time as a diagnostic, not a predictor.
3. Join metadata; M0 (ask amount, equity, valuation, team size, industry) → M1 (+ mean smile)
   → M2 (+ small prespecified expression set). Regularised logistic regression,
   season-aware CV; ROC-AUC, PR-AUC, Brier, with CIs. Outcomes: `Got Deal` and
   "≥1 offer" (`deal` + `offer_declined`).
4. Report as exploratory (n = 56); no causal claims.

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
| 31 Oct | `notes` column is team-internal — leave untouched |
| 2 Nov | Run Steps 2–8 locally on the M4 Pro, not on an Azure VM (footage must not be uploaded; compute is light) |
| 2 Nov | Frames are taken with ffmpeg `select` (first frame ≥ each whole second), not `fps=1`, because `fps=1` shifted frames by ~0.5 s against the shot cuts; shot lookup uses t + 0.025 s |
| 3 Nov | Face quality thresholds: height ≥ 60 px, blur ≥ 10, det_score ≥ 0.7 (blur 60 discarded sharp but dark faces) |
| 3 Nov | Founder ID step 4.1: cluster per pitch then across pitches; Shark names suggested from metadata presence columns, confirmed manually |
| 4 Nov | Shark flag thresholds: ≥ 0.25 shark, 0.15–0.25 uncertain (excluded), < 0.15 not shark; compared only with the pitch's panel |
| 4 Nov | `n_founders` corrected after founder review: IceShaker (#722) 1 → 5, Acton (#497) 2 → 1. Merge hints confirmed by user: all "same person" pairs + ValPark 307/308 merged; IceShaker 412/413 and BagBowl 87/88 are different people |
