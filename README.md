# Reading founders' faces

[![Shark Tank Face-Off presentation preview](docs/preview.jpg)](https://jamaisisolee.github.io/cv-final-project/)

**[Explore the interactive presentation](https://jamaisisolee.github.io/cv-final-project/)** · [Browse the results](results/README.md)

The presentation also opens locally from [`docs/index.html`](docs/index.html). Its interactive dots are synthetic; the displayed scores and summary statistics are study results.

Computer vision course project by Cecilia Lo Cicero, Jan, and Alissa Sharuda. We compare methods for recognising **displayed** facial expressions in *Shark Tank US* pitches. The four classes are neutral, happy, surprised, and negative (angry, sad, or fear). A second, exploratory analysis asks whether expression features add information about on-air investment outcomes.

The benchmark keeps founders, rather than individual frames, apart between support, validation, and test data. It contains 2,054 labelled faces: 748 in the support pool, 500 for validation, 186 in a random test sample, and 620 in a separately reported targeted test sample. The two test samples share held-out founders and are not independent replications. See [the data description](annotations/four_class/README.md) for the sampling limits.

## Findings

On the targeted test sample, the frozen combined model reached 0.651 macro-F1, compared with 0.589 for zero-shot CLIP and 0.453 for EmoNet. On the random test sample, the corresponding scores were 0.597, 0.562, and 0.509. These are scores for this small, deliberately sampled research dataset, not estimates for facial expressions in general.

CLIP's features carry strong founder identity information. Removing each founder's mean feature reduced identity leakage and helped a few-shot linear probe at K = 16 on the targeted test. Later pre-registered extensions based on identity directions, memory rescaling, and temporal smoothing did not beat their controls on test. The funding analysis involved only 56 pitches and found no reliable improvement from expression features. The [result tables and figures](results/README.md) give the exact settings, comparisons, and uncertainty intervals; [the execution record](EXECUTION_PLAN.md) documents when settings were selected and tested.

## Repository map

| Path | Purpose |
|---|---|
| `annotations/` | Pitch timing, founder splits, adjudicated expression labels, and four-class manifests |
| `scripts/` | Data preparation, feature extraction, models, evaluation, and result generation |
| `results/` | Shareable aggregate tables and figures; see its [index](results/README.md) |
| `docs/` | Interactive presentation and its locally hosted assets; the 3D dots are illustrative |
| `figures/pipeline.png` | Pipeline diagram |
| `EXECUTION_PLAN.md` | Dated experiment decisions and run record |
| `LABELLING_GUIDE.md` | Expression annotation rules and protocol |

The main reusable scripts are `prepare_four_class_data.py`, `clip_features.py`, `clip_zeroshot.py`, `clip_tip_adapter.py`, `linear_probe.py`, `identity_norm.py`, `emonet_predict.py`, `fusion.py`, `evaluate.py`, and `rq2.py`. Other scripts produce the documented diagnostics and figures. One-time scripts that established the included labels and selections remain where needed for provenance. The exact result-to-script map is in [results/README.md](results/README.md).

## Setup and reproduction

Python 3.14 and [uv](https://docs.astral.sh/uv/) are required:

```bash
uv sync --locked
uv run python scripts/prepare_four_class_data.py
```

The second command rebuilds the four-class CSVs from the committed annotation files. You can inspect the published aggregate results without running the models.

Run the small regression suite with `uv run python -m unittest discover -s tests -v` and the presentation illustration check with `node tests/presentation.test.cjs`.

The footage, extracted frames, face crops, feature arrays, model weights, and per-face predictions are **not** in this repository. They live under the ignored `data/` directory in the original research environment. Consequently, the full image pipeline and scoring commands cannot be rerun from a fresh clone alone. With the licensed source footage and the required third-party model weights, the processing stages are `extract_frames.py` → `detect_faces.py` → `cluster_faces.py` / `assign_founders.py` → `make_crops.py` → `clip_features.py` and the model scripts → `evaluate.py`. See the script docstrings and [execution record](EXECUTION_PLAN.md) for inputs, frozen settings, and order. Do not reselect settings on the test set.

## Data, ethics, and licenses

Face labels describe visible expressions, not a person's feelings or character. The targeted sample was selected using earlier model scores and does not estimate natural class prevalence. The exploratory funding analysis is observational and too small to support causal claims.

The [MIT license](LICENSE) covers original material in this repository. It does not grant rights to *Shark Tank* footage, face crops, third-party datasets, or model weights. [InsightFace's pretrained models](https://github.com/deepinsight/insightface#license) are restricted to noncommercial research; [EmoNet](https://github.com/face-analysis/emonet/blob/master/LICENSE.txt) has a separate CC BY-NC-ND 4.0 license. Obtain and use those materials under their own terms. No footage or crops are distributed here.
