"""Choose the zero-shot CLIP prompts on VALIDATION founders only.

We compare the small, pre-defined set of prompt recipes in clip_zeroshot.PROMPT_RECIPES (each has a 
stated reason) instead of searching thousands of word combinations, which would overfit the 500 
validation faces. Test faces are never scored.

For every backbone x view x recipe: validation macro-F1, accuracy and per-class F1.
The support-pool score is printed next to it for information only: if a recipe wins on
validation but not on support, its win is probably noise.

Choice rule (written before running): per backbone, the recipe with the highest validation
macro-F1 on the FACE view; "original" is kept if no recipe beats it by more than 0.01.

Output: data/predictions/prompt_tuning_validation.csv (+ printed confusion matrices).

Usage (from the repository root):
    uv run scripts/prompt_tuning.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_features import EXTRA_MODELS, MODELS, ROOT, VIEWS, load_features  # noqa: E402
from clip_zeroshot import OUR_CLASSES, PROMPT_RECIPES, VALIDATION, scores, text_features  # noqa: E402

SUPPORT = ROOT / "annotations" / "four_class" / "support_pool.csv"
MIN_GAIN = 0.01  # a recipe must beat "original" by more than this to be chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS + EXTRA_MODELS)
    parser.add_argument("--tag", default="", help="suffix for the output file (post-GATE runs)")
    args = parser.parse_args()
    val, sup = pd.read_csv(VALIDATION), pd.read_csv(SUPPORT)
    rows, preds = [], {}
    for backbone in args.models:
        txt = {r: text_features(backbone, r) for r in PROMPT_RECIPES}
        for view in VIEWS:
            feats, row_of = load_features(backbone, view)
            for recipe, t in txt.items():
                res = {}
                for split, df in [("val", val), ("support", sup)]:
                    # Cosine similarity of each face to each class prompt, times CLIP's usual scale of 100.
                    logits = 100 * feats[row_of[df["face_id"]].to_numpy()] @ t.T
                    pred = pd.Series([OUR_CLASSES[i] for i in logits.argmax(axis=1)])
                    res[split] = scores(df["label"].reset_index(drop=True), pred)
                    if split == "val":
                        preds[(backbone, view, recipe)] = pred
                rows.append({"backbone": backbone, "view": view, "recipe": recipe,
                             "val_macro_F1": res["val"]["macro_F1"], "val_accuracy": res["val"]["accuracy"],
                             **{f"val_{k}": v for k, v in res["val"].items() if k.startswith("F1_")},
                             "support_macro_F1_info": res["support"]["macro_F1"]})
            print(f"{backbone} {view}: done", flush=True)

    tab = pd.DataFrame(rows)
    out = ROOT / "data" / "predictions" / f"prompt_tuning_validation{args.tag}.csv"
    tab.to_csv(out, index=False)
    for backbone in args.models:
        for view in VIEWS:
            t = tab[(tab.backbone == backbone) & (tab.view == view)].sort_values("val_macro_F1", ascending=False)
            print(f"\n=== {backbone}, {view} view ===")
            print(t.drop(columns=["backbone", "view"]).round(3).to_string(index=False))

    print("\n=== CHOICE (rule: best validation macro-F1 on the face view; keep 'original' unless +0.01) ===")
    val_true = val["label"].reset_index(drop=True)
    for backbone in args.models:
        t = tab[(tab.backbone == backbone) & (tab.view == "face")].set_index("recipe")
        best = t["val_macro_F1"].idxmax()
        # Keep the original prompts unless another recipe wins by more than MIN_GAIN (guards against noise).
        chosen = best if t.loc[best, "val_macro_F1"] > t.loc["original", "val_macro_F1"] + MIN_GAIN else "original"
        print(f"{backbone}: chosen recipe = {chosen}  (validation macro-F1 {t.loc[chosen, 'val_macro_F1']:.3f}, "
              f"original {t.loc['original', 'val_macro_F1']:.3f})")
        print(pd.crosstab(val_true.rename("true"), preds[(backbone, "face", chosen)].rename("pred"))
              .reindex(index=OUR_CLASSES, columns=OUR_CLASSES, fill_value=0).to_string())
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
