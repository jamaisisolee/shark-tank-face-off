# Who, Not What: Identity Dominates CLIP Features in Few-Shot Expression Recognition on Unseen Founders

Cecilia Lo Cicero · Jan Szkulepa · Alissa Sharuda\
Final project, 20600 Deep Learning for Computer Vision, Bocconi University

[![Shark Tank Face-Off presentation preview](docs/preview.jpg)](https://jamaisisolee.github.io/shark-tank-face-off/)

**[Interactive presentation](https://jamaisisolee.github.io/shark-tank-face-off/)** ·
**[Beat CLIP game](https://jamaisisolee.github.io/shark-tank-face-off/beat-clip/)** ·
**[Report (PDF)](paper_final_public/main.pdf)** · [Results tables and figures](results/README.md) ·
[Scripts guide](scripts/README.md)

We recognise **displayed** facial expressions of founders in *Shark Tank US* pitches: neutral,
happy, surprised and negative (angry, sad or fear). We compare zero-shot CLIP, Tip-Adapter, a
linear probe and the expression specialist EmoNet on a new person-disjoint benchmark: 2,054
labelled faces of 90 founders from 56 pitches in 14 episodes, where no test founder appears in
the labelled support or validation data. An exploratory second question asks whether the
resulting expression features add information about funding outcomes.

## Main findings

**1. CLIP sees *who* before *what*.** Founder identity explains 64.9% of the variance of CLIP
ViT-B/16 face features and expression only 2.0%, and a face's nearest labelled neighbour is the
same person 99% of the time. Tip-Adapter's cache therefore retrieves look-alike people rather than
matching expressions: it votes worse than a constant guess, and validation switches it off.

**2. A label-free fix: subtract the person.** Subtracting each founder's mean feature over their
unlabelled frames lifts a 16-shot linear probe from 0.377 to 0.442 macro-F1 (+6.5 points, 95% CI
[+2.8, +9.5]). Two matched controls, subtracting the global mean or a *different* founder's mean,
do not, so the gain comes from removing identity rather than from re-centring.

**3. Splitting by face instead of by person inflates scores.** If the same founders appear on both
sides of the split, the linear probe gains +8.9 macro-F1 points just by recognising people.
Subtracting the founder's mean cuts this to +2.7; the controls change it by less than a point.

![Inflation from a random face split, with and without identity normalisation](results/figures/leakage_norm.png)

**4. On held-out founders, a general model beats the specialist.** With every setting frozen before
a single test run (macro-F1, 27 test founders):

| Model | Random test (186 faces) | Targeted test (620 faces) |
|---|---|---|
| Combined model (stacked) | **0.597** | **0.651** |
| Zero-shot CLIP ViT-B/16 | 0.562 | 0.589 |
| EmoNet (expression specialist) | 0.509 | 0.453 |

The random set keeps the natural class mix; the targeted set adds rare-class faces of the same
founders. The combined model agrees with a single annotator as well as a second human does
(Cohen's κ 0.58 vs. 0.53 between humans).

**5. Honest negatives.** Three pre-registered extensions (identity directions, a rescaled cache and
temporal smoothing) gained on validation but failed their test rule. In the exploratory funding
analysis, no feature set predicts deals in 56 pitches: every interval includes chance.

These are results on a small, deliberately sampled research dataset, not estimates for facial
expressions in general. The [results index](results/README.md) gives every number with its
confidence interval and the script that produced it.

## Repository map

| Path | Content |
|---|---|
| `annotations/` | Pitch timestamps, founder review, adjudicated expression labels (all manual work) |
| `annotations/four_class/` | The benchmark: 748 support / 500 validation / 186 random test + 620 targeted test faces, person-disjoint ([README](annotations/four_class/README.md)) |
| `scripts/` | Data pipeline, labelling tools, models, evaluation and figures, grouped by stage in the [scripts guide](scripts/README.md) |
| `results/` | Result tables, plots and every report figure as PNG (`figures/report/`); the [index](results/README.md) maps each paper figure and table to its file and script |
| `paper_final_public/` | The final report: PDF and LaTeX source (CVPR 2026 template), with face images replaced by placeholders |
| `tests/` | Regression tests for the scorer, the results export and the feature cache |
| `docs/` | Interactive presentation and Beat CLIP game, served on GitHub Pages; the 3D dots are illustrative, the scores are study results |
| `presentation/` | Interactive showcase slides (`faceoff_standalone.html` opens by double-click) |
| `EXECUTION_PLAN.md` | Dated record of every experiment decision, frozen setting and test run |
| `LABELLING_GUIDE.md` | Expression annotation rules |

The code keeps the stages apart: data processing (`extract_frames.py` … `prepare_four_class_data.py`),
features (`clip_features.py`, `emonet_predict.py`), models (`clip_zeroshot.py`, `clip_tip_adapter.py`,
`linear_probe.py`, `identity_norm.py`, `fusion.py`), test predictions at frozen settings
(`phase3_test_predictions.py`) and evaluation (`evaluate.py`, `error_analysis.py`, `rq2.py`). The
[scripts guide](scripts/README.md) lists every script by stage.

## Setup and reproduction

Python 3.14 and [uv](https://docs.astral.sh/uv/) are required:

```bash
uv sync --locked
uv run python scripts/prepare_four_class_data.py   # rebuilds the four-class CSVs from the annotations
uv run python -m unittest discover -s tests -v      # regression tests
uv run python scripts/plot_paper.py --public        # rebuilds the report figures from results/
```

Every number in the report is in a committed table under `results/tables/`, and the
[results index](results/README.md#reproduce-the-report) lists, for each paper figure and table, the
file it reads and the script that wrote it. From a fresh clone, `plot_paper.py --public` rebuilds
every report figure except the feature map (Fig. 4, which needs the CLIP features); the PDF then
compiles with `cd paper_final_public && tectonic -X compile main.tex` (or pdfLaTeX on Overleaf).

The footage, frames, face crops, feature arrays, model weights and per-face predictions are
**not** in this repository (the footage is copyrighted; they live in the git-ignored `data/`), so
the image pipeline cannot be rerun from a fresh clone. With licensed footage and the third-party
model weights, the stages are `extract_frames.py` → `detect_faces.py` → `cluster_faces.py` /
`assign_founders.py` → `make_crops.py` → `clip_features.py` and the model scripts →
`evaluate.py`; the [execution record](EXECUTION_PLAN.md) gives inputs, frozen settings and order.
Do not reselect settings on the test set.

## Data, ethics and licenses

Labels describe visible expressions, not a person's feelings or character. The funding analysis is
observational and too small to support causal claims. No frames or face crops are committed: in
the public report and in `results/figures/report/`, the two figures with faces show placeholders.

The [MIT license](LICENSE) covers original material in this repository. It does not grant rights to
*Shark Tank* footage, face crops, third-party datasets or model weights.
[InsightFace's pretrained models](https://github.com/deepinsight/insightface#license) are restricted
to noncommercial research; [EmoNet](https://github.com/face-analysis/emonet/blob/master/LICENSE.txt)
is licensed CC BY-NC-ND 4.0. Obtain and use those materials under their own terms.
