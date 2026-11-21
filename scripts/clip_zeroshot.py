"""Zero-shot CLIP: predict our 4 expression classes from text prompts alone (task B2, part 1).

"Zero-shot" = CLIP never sees one of our labelled faces. We write sentences such as
"a photo of a person with a happy facial expression", CLIP turns each sentence into
features, and every face gets the class whose sentences are most similar to it.

Prompts were fixed BEFORE looking at any results:
  - each class is described by one or more words (negative = sad, angry, scared, upset,
    the same emotions EmoNet's "negative" is built from)
  - every word goes into several sentence templates, and we average them (as in the CLIP paper)

Needs the features from scripts/clip_features.py (for the chosen --view).
Writes data/predictions/clip_zeroshot_<model>_<view>.csv (all crops) in the team's
predictions format, and prints the VALIDATION scores. Test faces are never scored.

Usage (from the repository root):
    uv run scripts/clip_zeroshot.py                 # face crops
    uv run scripts/clip_zeroshot.py --view wide     # wide crops
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_features import MODELS, ROOT, VIEWS, load_features, load_model  # noqa: E402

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

# Prompt recipes compared in Phase 2 ("tune templates on validation people only",
# EXECUTION_PLAN Step 7). A SMALL set fixed in advance, each with a reason, so that choosing on
# 500 validation faces does not overfit. "original" = the prompts fixed before any results.
CONTEXT_TEMPLATES = [
    "a photo of a person with a {} facial expression.",
    "a face that looks {}.",
    "a photo of a {} entrepreneur pitching on a TV show.",
    "a close-up of a {} face on a TV show.",
    "a TV screenshot of a person looking {}.",
]
EXPANDED_WORDS = {
    "neutral": ["neutral", "calm", "expressionless", "relaxed", "serious", "attentive"],
    "happy": ["happy", "smiling", "laughing", "cheerful"],
    "surprised": ["surprised", "astonished", "shocked", "amazed"],
    "negative": ["sad", "angry", "scared", "upset", "worried", "disappointed", "frustrated"],
}
PROMPT_RECIPES = {
    # the prompts fixed before any results (baseline)
    "original": (CLASS_WORDS, TEMPLATES),
    # more synonyms per class: averages out single-word quirks of CLIP
    "expanded_words": (EXPANDED_WORDS, TEMPLATES),
    # sentences that describe our domain (people pitching on TV)
    "context_templates": (CLASS_WORDS, CONTEXT_TEMPLATES),
    "expanded+context": (EXPANDED_WORDS, CONTEXT_TEMPLATES),
    # labelling guide: talking is NOT surprise, so describe talking faces as neutral
    "talking_neutral": ({**CLASS_WORDS, "neutral": CLASS_WORDS["neutral"] + ["talking", "speaking"]}, TEMPLATES),
    "talking_neutral+expanded+context": (
        {**EXPANDED_WORDS, "neutral": EXPANDED_WORDS["neutral"] + ["talking", "speaking"]}, CONTEXT_TEMPLATES),
    # one plain word per class (minimal prompts)
    "single_word": ({"neutral": ["neutral"], "happy": ["happy"], "surprised": ["surprised"],
                     "negative": ["upset"]}, TEMPLATES),
}
# Chosen in Phase 2 on validation founders (scripts/prompt_tuning.py, 19 Nov):
# rule fixed before running = best validation macro-F1 on the face view, keep "original" unless +0.01.
CHOSEN_RECIPE = {"RN50": "context_templates", "ViT-B-16": "talking_neutral+expanded+context",
                 # post-GATE test (20 Nov), same rule: prompt_tuning.py --models ViT-L-14 --tag _vitl
                 "ViT-L-14": "context_templates"}


def text_features(model_name: str, recipe: str | None = None) -> np.ndarray:
    """One feature vector per class: the average of all its sentences (4 x feature size)."""
    words, templates = PROMPT_RECIPES[recipe or CHOSEN_RECIPE[model_name]]
    model, _ = load_model(model_name, "cpu")  # only a few dozen sentences, the CPU is enough
    tokenizer = open_clip.get_tokenizer(model_name)
    out = []
    with torch.no_grad():
        for c in OUR_CLASSES:
            sentences = [t.format(w) for w in words[c] for t in templates]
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


def predictions_table(face_ids, probs, view, method, backbone, k, seed) -> pd.DataFrame:
    """The team's shared predictions format (NEXT_STEPS.md, Phase 0):
    face_id, view, method, backbone, K, seed, p_neutral, p_happy, p_surprised, p_negative, pred
    """
    pred = pd.DataFrame(
        {
            "face_id": list(face_ids),
            "view": view,
            "method": method,
            "backbone": backbone,
            "K": k,
            "seed": seed,
        }
    )
    for i, c in enumerate(OUR_CLASSES):
        pred[f"p_{c}"] = probs[:, i]
    pred["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=VIEWS, default="face", help="which crop features to use")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    args = parser.parse_args()

    val = pd.read_csv(VALIDATION)
    val = val[val["label_source"] == "adjudicated"]  # two-annotator labels only
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in args.models:
        img, row_of = load_features(name, args.view)  # from clip_features.py
        txt = text_features(name)  # 4 x feature size

        # Similarity of every face to every class; x100 is CLIP's own scale before softmax.
        logits = 100 * img @ txt.T
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()

        pred = predictions_table(row_of.index, probs, args.view, "zeroshot", name, 0, 0)
        out = PRED_DIR / f"clip_zeroshot_{name}_{args.view}.csv"
        pred.to_csv(out, index=False)
        print(f"Saved {len(pred)} rows to {out.relative_to(ROOT)}")

        df = val.merge(pred[["face_id", "pred"]], on="face_id")
        if len(df) < len(val):
            print(f"  Note: only {len(df)} of {len(val)} validation faces have features.")
        rows.append({"model": name, "n_faces": len(df), **scores(df["label"], df["pred"])})
        print(f"\nConfusion matrix, {name}, {args.view} view (rows = true, columns = predicted):")
        print(
            pd.crosstab(df["label"], df["pred"]).reindex(
                index=OUR_CLASSES, columns=OUR_CLASSES, fill_value=0
            )
        )
        print()

    print(f"Validation scores, {args.view} view:")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
