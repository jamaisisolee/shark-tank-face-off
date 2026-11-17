"""Turn EmoNet's 8-class probabilities into our 4 classes and check them on validation faces.

Mapping (decided BEFORE looking at any results, see NEXT_STEPS.md task B3 / decision D4):
    neutral  -> neutral
    happy    -> happy
    surprise -> surprised
    sad + fear + anger -> negative
    disgust, contempt  -> not used (our labelling guide sends those faces to "uncertain",
                          which is excluded), so we drop them and rescale the rest to sum to 1.

Usage (from the repository root, after running scripts/emonet_predict.py):
    uv run scripts/emonet_map.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "data" / "predictions" / "emonet_8.csv"
OUT = ROOT / "data" / "predictions" / "emonet_4class.csv"
VALIDATION = ROOT / "annotations" / "four_class" / "validation.csv"

OUR_CLASSES = ["neutral", "happy", "surprised", "negative"]
MAPPING = {
    "neutral": ["p_neutral"],
    "happy": ["p_happy"],
    "surprised": ["p_surprise"],
    "negative": ["p_sad", "p_fear", "p_anger"],
}


def map_to_four(pred: pd.DataFrame) -> pd.DataFrame:
    """Add up EmoNet's probabilities into our 4 classes."""
    out = pd.DataFrame({"face_id": pred["face_id"]})
    for ours, theirs in MAPPING.items():
        out[f"p_{ours}"] = pred[theirs].sum(axis=1)
    # Rescale so the 4 probabilities sum to 1 (disgust + contempt were dropped).
    cols = [f"p_{c}" for c in OUR_CLASSES]
    out[cols] = out[cols].div(out[cols].sum(axis=1), axis=0)
    out["pred"] = out[cols].idxmax(axis=1).str.removeprefix("p_")
    return out


def main() -> None:
    four = map_to_four(pd.read_csv(PRED))
    four.to_csv(OUT, index=False)
    print(f"Saved {len(four)} rows to {OUT.relative_to(ROOT)}")

    # Quick check on VALIDATION faces only (never the test set before labels are frozen).
    # Only adjudicated (two-annotator) labels; provisional pre-labels are skipped.
    val = pd.read_csv(VALIDATION)
    val = val[val["label_source"] == "adjudicated"]
    df = val.merge(four, on="face_id")
    print(f"\nValidation faces with a prediction: {len(df)}")

    correct = df["label"] == df["pred"]
    print(f"Accuracy: {correct.mean():.2f}")

    # Per class: recall = of the faces that ARE this class, how many did EmoNet get?
    #            precision = of the faces EmoNet CALLED this class, how many were right?
    f1s = []
    print(f"\n{'class':<10} {'n':>4} {'recall':>7} {'precision':>10} {'F1':>5}")
    for c in OUR_CLASSES:
        tp = ((df["label"] == c) & (df["pred"] == c)).sum()
        n_true, n_pred = (df["label"] == c).sum(), (df["pred"] == c).sum()
        rec = tp / n_true if n_true else 0.0
        prec = tp / n_pred if n_pred else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        print(f"{c:<10} {n_true:>4} {rec:>7.2f} {prec:>10.2f} {f1:>5.2f}")
    print(f"\nMacro-F1 (average F1 over the 4 classes): {sum(f1s) / len(f1s):.2f}")

    # Confusion matrix: rows = true label, columns = EmoNet's prediction.
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(
        pd.crosstab(df["label"], df["pred"]).reindex(
            index=OUR_CLASSES, columns=OUR_CLASSES, fill_value=0
        )
    )


if __name__ == "__main__":
    main()