"""Identity normalisation of CLIP features (our method extension, NEXT_STEPS.md Phase 1.2).

Problem: to CLIP, two faces of the SAME person are far more alike (similarity ~0.88) than two
faces with the same EXPRESSION from different people (~0.68). So Tip-Adapter's cache mostly
finds look-alike people, not matching expressions.

Fix: subtract "what this founder's face usually looks like" before comparing faces:
    x_normalised = (x - mean of this founder's faces) / length
What is left is mostly how this face DIFFERS from the person's usual face: the expression.

The founder mean uses only that founder's UNLABELLED faces (never a face that has an
expression label), so no label information leaks in. This is allowed at test time: we know
which faces belong to which founder from face clustering, without any expression labels.

Controls (so we can tell WHY it helps, if it helps):
    "random"  subtract a random OTHER founder's mean   -> same operation, wrong person
    "global"  subtract the mean of all unlabelled faces -> plain re-centring, no identity
If only "founder" helps, the gain comes from removing identity, not from re-centring.

Modes: "none" | "founder" | "random" | "global"
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FOUNDER_FACES = ROOT / "data" / "faces" / "founder_faces.parquet"
LABEL_FILES = [
    ROOT / "annotations" / "expression_labels.csv",
    ROOT / "annotations" / "four_class" / "manifest.csv",
]
NORM_MODES = ["none", "founder", "random", "global"]


def labelled_face_ids() -> set[str]:
    """Every face that has an expression label anywhere (support, validation or test)."""
    ids: set[str] = set()
    for f in LABEL_FILES:
        ids |= set(pd.read_csv(f)["face_id"])
    return ids


def normalise_features(feats: np.ndarray, row_of: pd.Series, mode: str, seed: int = 0) -> np.ndarray:
    """Return a copy of ALL features with the chosen mean subtracted, each row back to length 1.

    feats  : (crops x feature size), as saved by clip_features.py
    row_of : face_id -> row number in feats
    """
    if mode == "none":
        return feats
    if mode not in NORM_MODES:
        raise ValueError(f"unknown mode {mode!r}, choose from {NORM_MODES}")

    faces = pd.read_parquet(FOUNDER_FACES, columns=["face_id", "founder_id"])
    faces = faces[faces["face_id"].isin(row_of.index)].copy()
    faces["row"] = row_of[faces["face_id"]].to_numpy()
    unlabelled = faces[~faces["face_id"].isin(labelled_face_ids())]

    # Mean feature per founder, from unlabelled faces only.
    founders = sorted(unlabelled["founder_id"].unique())
    means = {
        f: feats[unlabelled.loc[unlabelled["founder_id"] == f, "row"].to_numpy()].mean(axis=0)
        for f in founders
    }
    global_mean = feats[unlabelled["row"].to_numpy()].mean(axis=0)

    if mode == "global":
        subtract_of = {f: global_mean for f in faces["founder_id"].unique()}
    elif mode == "founder":
        subtract_of = means
    else:  # "random": every founder gets another founder's mean (never their own), fixed by seed
        rng = np.random.default_rng(seed)
        while True:
            shuffled = rng.permutation(founders)
            if not any(a == b for a, b in zip(founders, shuffled)):
                break
        subtract_of = {a: means[b] for a, b in zip(founders, shuffled)}

    out = feats.copy()
    for founder, rows in faces.groupby("founder_id")["row"]:
        out[rows.to_numpy()] = feats[rows.to_numpy()] - subtract_of[founder]
    # Crops without a founder (should not happen) keep their raw features.
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out.astype(np.float32)
