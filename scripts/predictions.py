"""Shared helpers for reading prediction files and the labelled faces they score.

Prediction file format (one CSV per run, agreed in the team plan):

    face_id, view, method, backbone, K, seed,
    p_neutral, p_happy, p_surprised, p_negative, pred

`K` and `seed` are empty for methods without a support set (zero-shot CLIP, EmoNet).
Used by error_analysis.py, face_grid.py and make_fake_predictions.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "annotations" / "four_class" / "manifest.csv"
FACES = ROOT / "data" / "faces" / "faces.parquet"

CLASSES = ["neutral", "happy", "surprised", "negative"]
PRED_COLUMNS = ["face_id", "view", "method", "backbone", "K", "seed",
                *[f"p_{c}" for c in CLASSES], "pred"]
# One model run = one value of these; seeds are the Tip-Adapter / probe draws.
RUN_KEYS = ["method", "backbone", "view", "K"]

# Evaluation sets: Round 1 random test and targeted test are always kept apart.
SPLITS = {
    "validation": lambda m: m["split"] == "validation",
    "test_random": lambda m: (m["split"] == "test") & (m["selection_group"] == "round1_random"),
    "test_targeted": lambda m: (m["split"] == "test") & (m["selection_group"] == "targeted"),
}


def load_faces(split: str) -> pd.DataFrame:
    """Labelled faces of one evaluation set, with tags and image-quality columns.

    Blur and face-size bins are tertiles over all 2,054 benchmark faces, so the bins
    are the same for every split.
    """
    if split not in SPLITS:
        raise SystemExit(f"unknown split {split!r}; choose from {list(SPLITS)}")
    m = pd.read_csv(MANIFEST)
    q = pd.read_parquet(FACES, columns=["face_id", "blur", "face_height_px"])
    m = m.merge(q, on="face_id", how="left", validate="one_to_one")
    # Higher blur score = sharper image (variance of the Laplacian).
    m["sharpness"] = pd.qcut(m["blur"], 3, labels=["blurry", "medium", "sharp"])
    m["face_size"] = pd.qcut(m["face_height_px"], 3, labels=["small", "medium", "large"])
    return m[SPLITS[split](m)].reset_index(drop=True)


REQUIRED_PRED_COLUMNS = ["face_id", *[f"p_{c}" for c in CLASSES], "pred"]


def load_predictions(paths) -> pd.DataFrame:
    """Read and check one or more prediction files."""
    frames = []
    for p in paths:
        p = Path(p)
        d = pd.read_csv(p)
        missing = [c for c in REQUIRED_PRED_COLUMNS if c not in d.columns]
        if missing:
            raise SystemExit(f"{p}: missing columns {missing}")
        bad = set(d["pred"]) - set(CLASSES)
        if bad:
            raise SystemExit(f"{p}: unknown classes in pred: {sorted(bad)}")
        if "method" not in d.columns:
            d["method"] = "emonet" if p.stem.startswith("emonet") else p.stem
        for col in ["view", "backbone", "K", "seed"]:
            if col not in d.columns:
                d[col] = "-"
        # Optional `norm` column (identity normalisation, Cecilia's Phase 2 files): keep the
        # runs apart by adding the norm to the method name, e.g. tip_adapter+founder.
        if "norm" in d.columns:
            norm = d["norm"].fillna("none").astype(str)
            d["method"] = np.where(norm == "none", d["method"], d["method"] + "+" + norm)
        frames.append(d[PRED_COLUMNS])
    if not frames:
        raise SystemExit("no prediction files given")
    d = pd.concat(frames, ignore_index=True)
    # Empty K / seed (zero-shot, EmoNet) become "-" so they group cleanly.
    for c in ["backbone", "view", "K", "seed"]:
        d[c] = d[c].fillna("-").astype(str).str.replace(r"\.0$", "", regex=True)
    return d


def run_label(row) -> str:
    """Short readable name for one model run, e.g. 'tip_adapter ViT-B/16 face K=16'."""
    parts = [row["method"]]
    if row["backbone"] != "-":
        parts.append(row["backbone"])
    if row["view"] != "-":
        parts.append(row["view"])
    if row["K"] != "-":
        parts.append(f"K={row['K']}")
    return " ".join(parts)


def macro_f1(y_true, y_pred, classes=CLASSES) -> float:
    """Macro-F1 over `classes` (default: all four; a class never predicted correctly
    scores 0). For small subgroups pass only the classes present in y_true, so a
    class with no examples there does not count as a zero."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1s = []
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def to_md(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without extra dependencies."""
    if index:
        df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)
