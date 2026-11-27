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


# ---------------------------------------------------------------------------------------------
# Phase 4 (B2.14, post-GATE, pre-registered in EXECUTION_PLAN.md section 4.1):
# remove identity DIRECTIONS instead of each person's average.
#
# Founder normalisation needs many faces of the same person at test time (to compute their mean).
# Here we instead learn, once, the directions in CLIP space along which PEOPLE differ, and project
# them out of every feature. That works on a single face of someone never seen before.
#   "subspace" (ours): top-k directions of the support founders' mean faces (between-person axes)
#   "pca"     control: top-k directions of all faces (high variance, not specifically identity)
#   "randdir" control: k random orthonormal directions (is it just losing dimensions?)
# Everything is fitted on the UNLABELLED faces of the 45 SUPPORT founders only: no expression
# labels, and validation/test people are never used, so "works on new people" is honest.
# ---------------------------------------------------------------------------------------------
MANIFEST = ROOT / "annotations" / "four_class" / "manifest.csv"
SUBSPACE_MODES = ["subspace", "pca", "randdir"]
SUBSPACE_KS = [4, 8, 16, 24, 32, 44]  # 44 = all between-founder directions (45 founders, centred)
RANDDIR_SEEDS = range(5)


def support_fit_rows(row_of: pd.Series) -> np.ndarray:
    """Feature rows of the unlabelled faces of the support founders (the only faces we fit on)."""
    m = pd.read_csv(MANIFEST, usecols=["founder_id", "split"])
    founders = set(m.loc[m["split"] == "support", "founder_id"])
    faces = pd.read_parquet(FOUNDER_FACES, columns=["face_id", "founder_id"])
    faces = faces[faces["founder_id"].isin(founders) & ~faces["face_id"].isin(labelled_face_ids())
                  & faces["face_id"].isin(row_of.index)]
    return row_of[faces["face_id"]].to_numpy(), faces["founder_id"].to_numpy()


def fit_directions(feats: np.ndarray, row_of: pd.Series, mode: str, seed: int = 0) -> np.ndarray:
    """Directions to remove, one per row, most important first (orthonormal)."""
    rows, founder = support_fit_rows(row_of)
    x = feats[rows].astype(np.float64)
    if mode == "subspace":
        means = np.stack([x[founder == f].mean(axis=0) for f in sorted(set(founder))])
        return np.linalg.svd(means - means.mean(axis=0), full_matrices=False)[2][: len(means) - 1]
    if mode == "pca":
        return np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2]
    if mode == "randdir":
        q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((feats.shape[1], feats.shape[1])))
        return q.T
    raise ValueError(f"unknown mode {mode!r}, choose from {SUBSPACE_MODES}")


def remove_directions(x: np.ndarray, directions: np.ndarray, k: int) -> np.ndarray:
    """x minus its component along the first k directions, each row back to length 1."""
    d = directions[:k]
    out = x - (x @ d.T) @ d
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def project_features(feats: np.ndarray, row_of: pd.Series, mode: str, k: int, recentre: bool,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """All features with k directions removed (optionally re-centred), plus the directions used.

    recentre: removing directions leaves the shared "this is a face" component, so all cosines
    rise (~0.85). Re-centring subtracts the mean of the transformed support-founder unlabelled
    faces, then normalises again.
    """
    directions = fit_directions(feats, row_of, mode, seed)
    out = remove_directions(feats.astype(np.float64), directions, k)
    if recentre:
        rows, _ = support_fit_rows(row_of)
        out = out - out[rows].mean(axis=0)
        out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out.astype(np.float32), directions
