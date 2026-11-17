"""Tip-Adapter: improve zero-shot CLIP with a few labelled faces per class (task B2, part 2).

Tip-Adapter (Zhang et al., 2022) is "training-free": nothing is trained, we only store examples.
  1. Pick K labelled SUPPORT faces per class. Their CLIP features are the cache "keys",
     their labels (one-hot) are the cache "values".
  2. For a new face f, measure how similar it is to every stored face:
         affinity = exp(-beta * (1 - f . key))
     (1 = identical, near 0 = very different)
  3. Final score = zero-shot CLIP score + alpha * (affinity x values)
     -> the zero-shot guess, nudged towards the classes of the most similar stored faces.
  alpha = how much to trust the stored faces; beta = how sharply only very similar faces count.

Rules from the plan (NEXT_STEPS.md, B2/B5):
  - support faces come ONLY from support founders, at most 2 per founder per class
  - K = 1, 4, 8, 16 per class, 10 random draws (seeds) per K -> report mean and spread
  - alpha/beta chosen on VALIDATION; the test set is never touched here
If a class has fewer faces than K (e.g. surprised), all of its available faces are used.

Needs scripts/clip_features.py (features) and scripts/clip_zeroshot.py (prompts).

Usage (from the repository root):
    uv run scripts/clip_tip_adapter.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_features import MODELS, OUT_DIR, ROOT  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, scores, text_features  # noqa: E402

SUPPORT = ROOT / "annotations" / "four_class" / "support_pool.csv"
K_VALUES = [1, 4, 8, 16]
SEEDS = range(10)
MAX_PER_FOUNDER = 2
DEFAULT_ALPHA, DEFAULT_BETA = 1.0, 5.5  # values from the Tip-Adapter paper
ALPHAS = [0.5, 1.0, 2.0, 3.0]  # small grid searched on validation
BETAS = [1.0, 3.0, 5.5, 8.0]


def draw_support(pool: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """K faces per class, at most MAX_PER_FOUNDER per founder per class, chosen at random."""
    rng = np.random.default_rng(seed)
    picked = []
    for c in OUR_CLASSES:
        faces = pool[pool["label"] == c].sample(frac=1, random_state=rng)  # shuffle
        faces = faces[faces.groupby("founder_id").cumcount() < MAX_PER_FOUNDER]
        picked.append(faces.head(k))
    return pd.concat(picked)


def tip_logits(query, keys, values, zero_shot, alpha, beta):
    """Tip-Adapter's formula: zero-shot score + alpha * affinity x one-hot labels."""
    affinity = np.exp(-beta * (1 - query @ keys.T))
    return zero_shot + alpha * affinity @ values


def main() -> None:
    val = pd.read_csv(VALIDATION)
    val = val[val["label_source"] == "adjudicated"]
    pool = pd.read_csv(SUPPORT)
    pool = pool[pool["label_source"] == "adjudicated"]  # only these have crops on this laptop

    rows = []
    for name in MODELS:
        feats = np.load(OUT_DIR / f"clip_{name}.npy")
        row_of = pd.read_csv(OUT_DIR / f"clip_{name}_index.csv").set_index("face_id")["row"]
        sup_pool = pool[pool["face_id"].isin(row_of.index)]
        v = val[val["face_id"].isin(row_of.index)]
        q = feats[row_of[v["face_id"]].to_numpy()]  # validation features
        zero_shot = 100 * q @ text_features(name).T  # same zero-shot scores as clip_zeroshot.py
        pool_counts = sup_pool["label"].value_counts().reindex(OUR_CLASSES).to_dict()
        print(f"{name}: {len(v)} validation faces, support pool {pool_counts}")

        for k in K_VALUES:
            draws = []
            for seed in SEEDS:
                sup = draw_support(sup_pool, k, seed)
                keys = feats[row_of[sup["face_id"]].to_numpy()]
                values = np.eye(len(OUR_CLASSES))[sup["label"].map(OUR_CLASSES.index)]
                draws.append((sup, keys, values))
            n_used = draws[0][0]["label"].value_counts().reindex(OUR_CLASSES).to_dict()

            # Score every alpha/beta pair, averaged over the 10 draws.
            for alpha in ALPHAS:
                for beta in BETAS:
                    f1s = []
                    for _, keys, values in draws:
                        logits = tip_logits(q, keys, values, zero_shot, alpha, beta)
                        pred = pd.Series([OUR_CLASSES[i] for i in logits.argmax(axis=1)])
                        f1s.append(scores(v["label"].reset_index(drop=True), pred)["macro_F1"])
                    rows.append(
                        {
                            "model": name,
                            "K": k,
                            "alpha": alpha,
                            "beta": beta,
                            "macro_F1_mean": np.mean(f1s),
                            "macro_F1_sd": np.std(f1s),
                            "support_used": n_used,
                        }
                    )

        # K = 0 row: plain zero-shot, no support faces.
        zs = scores(
            v["label"].reset_index(drop=True),
            pd.Series([OUR_CLASSES[i] for i in zero_shot.argmax(axis=1)]),
        )
        rows.append(
            {
                "model": name,
                "K": 0,
                "alpha": 0,
                "beta": 0,
                "macro_F1_mean": zs["macro_F1"],
                "macro_F1_sd": 0.0,
                "support_used": {},
            }
        )

    res = pd.DataFrame(rows)
    out = ROOT / "data" / "predictions" / "tip_adapter_validation_grid.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    show = ["model", "K", "alpha", "beta", "macro_F1_mean", "macro_F1_sd"]
    print("\nWith the paper's default alpha=1, beta=5.5 (K=0 = zero-shot, no support faces):")
    default = res[
        ((res["alpha"] == DEFAULT_ALPHA) & (res["beta"] == DEFAULT_BETA)) | (res["K"] == 0)
    ]
    print(default.sort_values(["model", "K"])[show].round(3).to_string(index=False))

    print("\nBest alpha/beta per model and K (chosen on validation, mean over 10 draws):")
    best = res[res["K"] > 0].loc[lambda d: d.groupby(["model", "K"])["macro_F1_mean"].idxmax()]
    print(best.sort_values(["model", "K"])[show].round(3).to_string(index=False))

    print("\nSupport faces actually used per class:")
    for k in K_VALUES:
        print(f"  K={k}: {res[res['K'] == k]['support_used'].iloc[0]}")
    print(f"\nFull grid saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()