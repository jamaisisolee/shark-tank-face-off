"""Per-class correction ("class calibration") for models that never saw our labelled faces.

Problem: zero-shot CLIP and EmoNet have their own idea of how often each class appears.
On Shark Tank they predict "negative"/"surprised" far too often and "neutral" too rarely.

Fix: add one number per class to the model's log-probabilities,
        score_c = log p_c + b_c         (b_neutral fixed at 0)
and pick b to maximise macro-F1 on the SUPPORT faces (labelled, but different founders from
validation and test). Validation and test are never used to choose b.

ONLY valid for methods that were NOT trained on the support faces (zero-shot CLIP, EmoNet, and
combinations of the two). A probe or Tip-Adapter has already used the support labels, so
correcting it on the same faces would be circular; those need founder-grouped cross-validation.
In the paper call this "zero-shot + class calibration": it uses the support labels.

Input: one or more predictions files (face_id + p_neutral, p_happy, p_surprised, p_negative).
Several files are combined by averaging their log-probabilities (equal weights).

Usage (from the repository root):
    uv run scripts/calibrate.py data/predictions/clip_zeroshot_ViT-B-16_face.csv
    uv run scripts/calibrate.py data/predictions/emonet_4class.csv
    uv run scripts/calibrate.py data/predictions/clip_zeroshot_ViT-B-16_face.csv \
                                data/predictions/emonet_4class.csv --name zeroshot+emonet_face
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_zeroshot import OUR_CLASSES, VALIDATION  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SUPPORT = ROOT / "annotations" / "four_class" / "support_pool.csv"
PRED_DIR = ROOT / "data" / "predictions"
COLS = [f"p_{c}" for c in OUR_CLASSES]
GRID = np.round(np.arange(-6.0, 3.01, 0.25), 2)  # candidate corrections per class (wide: EmoNet needs < -3)


def macro_f1(true: np.ndarray, pred: np.ndarray) -> float:
    """Macro-F1 on class indices (fast numpy version of clip_zeroshot.scores)."""
    f1s = []
    for c in range(len(OUR_CLASSES)):
        tp = np.sum((true == c) & (pred == c))
        p, r = np.sum(pred == c), np.sum(true == c)
        prec, rec = (tp / p if p else 0.0), (tp / r if r else 0.0)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def fit_bias(logp: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Exhaustive search over GRID for the 3 non-neutral classes (neutral stays 0).
    Ties are broken towards the smallest correction (stay close to the original model)."""
    best, best_key = None, None
    for b in itertools.product([0.0], GRID, GRID, GRID):
        b = np.array(b)
        s = macro_f1(y, (logp + b).argmax(axis=1))
        key = (round(s, 6), -np.abs(b).sum())
        if best_key is None or key > best_key:
            best, best_key = b, key
    return best, best_key[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", help="predictions CSV(s) with face_id and p_<class>")
    parser.add_argument("--name", default=None, help="name for the output (default: from the file)")
    args = parser.parse_args()

    # Combine the files: average of log-probabilities over the methods (equal weights).
    logp = None
    for f in args.files:
        d = pd.read_csv(f).set_index("face_id")[COLS]
        lp = np.log(d.clip(lower=1e-9))
        logp = lp if logp is None else (logp + lp.reindex(logp.index))
    logp = (logp / len(args.files)).dropna()
    name = args.name or Path(args.files[0]).stem

    idx = {c: i for i, c in enumerate(OUR_CLASSES)}
    sup = pd.read_csv(SUPPORT)
    val = pd.read_csv(VALIDATION)
    sup = sup[sup["face_id"].isin(logp.index)]
    val = val[val["face_id"].isin(logp.index)]
    ys, yv = sup["label"].map(idx).to_numpy(), val["label"].map(idx).to_numpy()

    b, f1_sup = fit_bias(logp.loc[sup["face_id"]].to_numpy(), ys)
    lv = logp.loc[val["face_id"]].to_numpy()
    before, after = macro_f1(yv, lv.argmax(axis=1)), macro_f1(yv, (lv + b).argmax(axis=1))

    print(f"{name}: {len(sup)} support faces (choose correction), {len(val)} validation faces (score)")
    print(f"  correction (neutral/happy/surprised/negative): {b.tolist()}")
    print(f"  support macro-F1 after correction: {f1_sup:.3f}")
    print(f"  VALIDATION macro-F1: {before:.3f} -> {after:.3f}")
    pv = (lv + b).argmax(axis=1)
    print("  validation confusion after correction (rows = true, columns = predicted):")
    print(pd.crosstab(pd.Series([OUR_CLASSES[i] for i in yv], name="true"),
                      pd.Series([OUR_CLASSES[i] for i in pv], name="pred"))
          .reindex(index=OUR_CLASSES, columns=OUR_CLASSES, fill_value=0).to_string())

    # Corrected predictions for every crop, in the shared format.
    z = logp.to_numpy() + b
    probs = np.exp(z - z.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    out = pd.DataFrame(probs, index=logp.index, columns=COLS).reset_index()
    out.insert(1, "method", f"{name}+calib")
    out["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
    out_file = PRED_DIR / f"{name}_calibrated.csv"
    out.to_csv(out_file, index=False)

    summary = {"name": name, "files": [str(f) for f in args.files], "bias": b.tolist(),
               "support_macro_F1": f1_sup, "val_macro_F1_before": before, "val_macro_F1_after": after}
    with open(PRED_DIR / "calibration_summary.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary) + "\n")
    print(f"  saved {out_file.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
