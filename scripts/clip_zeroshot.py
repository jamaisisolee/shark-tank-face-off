"""Zero-shot CLIP: predict our 4 expression classes from text prompts alone (task B2, part 1).

"Zero-shot" = CLIP never sees one of our labelled faces. We write sentences such as
"a photo of a person with a happy facial expression", CLIP turns each sentence into
features, and every face gets the class whose sentences are most similar to it.

Prompts were fixed BEFORE looking at any results:
  - each class is described by one or more words (negative = sad, angry, scared, upset,
    the same emotions EmoNet's "negative" is built from)
  - every word goes into several sentence templates, and we average them (as in the CLIP paper)

Needs the features from scripts/clip_features.py.
Writes data/predictions/clip_zeroshot_<model>.csv (all crops) and prints the
VALIDATION scores (same 122 adjudicated faces as EmoNet). Test faces are never scored.

Usage (from the repository root):
    uv run scripts/clip_zeroshot.py
"""
import sys
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_features import MODELS, OUT_DIR, ROOT, load_model  # noqa: E402

VALIDATION = ROOT / "annotations" / "four_class" / "validation.csv"
PRED_DIR = ROOT / "data" / "predictions"

OUR_CLASSES = ["neutral", "happy", "surprised", "negative"]
CLASS_WORDS = {
    "neutral": ["neutral", "calm", "expressionless"],
    "happy": ["happy", "smiling"],
    "surprised": ["surprised", "astonished"],
    "negative": ["sad", "angry", "scared", "upset"],
}
TEMPLATES = [
    "a photo of a person with a {} facial expression.",
    "a photo of a {} looking face.",
    "a close-up photo of a {} person.",
    "a face that looks {}.",
    "a cropped photo of a {} face from a TV show.",
]


def text_features(model_name: str) -> np.ndarray:
    """One feature vector per class: the average of all its sentences (4 x feature size)."""
    model, _ = load_model(model_name, "cpu")
    tokenizer = open_clip.get_tokenizer(model_name)
    out = []
    with torch.no_grad():
        for c in OUR_CLASSES:
            sentences = [t.format(w) for w in CLASS_WORDS[c] for t in TEMPLATES]
            f = model.encode_text(tokenizer(sentences))
            f = f / f.norm(dim=-1, keepdim=True)  # each sentence length 1
            f = f.mean(dim=0)  # average over the sentences
            out.append((f / f.norm()).numpy())  # back to length 1
    return np.stack(out)


def scores(true: pd.Series, pred: pd.Series) -> dict[str, float]:
    """Accuracy, macro-F1 and F1 per class (same definitions as emonet_map.py)."""
    f1 = {}
    for c in OUR_CLASSES:
        tp = ((true == c) & (pred == c)).sum()
        prec = tp / (pred == c).sum() if (pred == c).sum() else 0.0
        rec = tp / (true == c).sum() if (true == c).sum() else 0.0
        f1[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        "accuracy": (true == pred).mean(),
        "macro_F1": sum(f1.values()) / len(f1),
        **{f"F1_{c}": v for c, v in f1.items()},
    }


def main() -> None:
    val = pd.read_csv(VALIDATION)
    val = val[val["label_source"] == "adjudicated"]  # two-annotator labels only
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in MODELS:
        img = np.load(OUT_DIR / f"clip_{name}.npy")  # crops x feature size, from clip_features.py
        index = pd.read_csv(OUT_DIR / f"clip_{name}_index.csv")
        txt = text_features(name)  # 4 x feature size

        # Similarity of every face to every class; x100 is CLIP's own scale before softmax.
        logits = 100 * img @ txt.T
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

        pred = pd.DataFrame({"face_id": index["face_id"]})
        for i, c in enumerate(OUR_CLASSES):
            pred[f"p_{c}"] = probs[:, i]
        pred["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
        out = PRED_DIR / f"clip_zeroshot_{name}.csv"
        pred.to_csv(out, index=False)
        print(f"Saved {len(pred)} rows to {out.relative_to(ROOT)}")

        df = val.merge(pred, on="face_id")
        rows.append({"model": name, "n_faces": len(df), **scores(df["label"], df["pred"])})
        print(f"\nConfusion matrix, {name} (rows = true, columns = predicted):")
        print(
            pd.crosstab(df["label"], df["pred"]).reindex(
                index=OUR_CLASSES, columns=OUR_CLASSES, fill_value=0
            )
        )
        print()

    print("Validation scores (EmoNet for comparison: accuracy 0.59, macro-F1 0.49):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()