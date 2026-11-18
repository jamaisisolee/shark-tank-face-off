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

Rules from the plan (NEXT_STEPS.md, Phase 1 and section 2):
  - support faces come ONLY from support founders
  - K = 1, 4, 8, 16, 32 per class: at most 2 faces per founder per class, 10 random draws
    (seeds) per K -> report mean and spread. If a class runs out of eligible faces
    (e.g. surprised at K = 32), all of them are used and the real count is printed.
  - K = "all": the whole support pool (748 faces), no per-founder cap. It is one fixed
    cache, so there is a single draw and no spread.
  - alpha/beta chosen on VALIDATION; the test set is never touched here

Needs scripts/clip_features.py (features, for the chosen --view).

Usage (from the repository root):
    uv run scripts/clip_tip_adapter.py                 # face crops
    uv run scripts/clip_tip_adapter.py --view wide     # wide crops
    uv run scripts/clip_tip_adapter.py --norm founder  # identity-normalised cache (extension)
    (--norm random / --norm global are its two controls; see scripts/identity_norm.py)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_features import MODELS, ROOT, VIEWS, load_features  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, scores, text_features  # noqa: E402
from identity_norm import NORM_MODES, normalise_features  # noqa: E402

SUPPORT = ROOT / "annotations" / "four_class" / "support_pool.csv"
K_VALUES = [1, 4, 8, 16, 32, "all"]
SEEDS = range(10)
MAX_PER_FOUNDER = 2
DEFAULT_ALPHA, DEFAULT_BETA = 1.0, 5.5  # values from the Tip-Adapter paper
# Grid searched on validation. Wide on purpose: faces all look alike to CLIP, so the best
# settings can be far from the paper's ImageNet defaults (a first, narrower grid had its best
# values on the edges: alpha = 0.5, the smallest, and beta = 8, the largest).
ALPHAS = [0.01, 0.03, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
BETAS = [1.0, 3.0, 5.5, 8.0, 12.0, 16.0, 24.0, 32.0, 50.0]


def draw_support(pool: pd.DataFrame, k, seed: int) -> pd.DataFrame:
    """K faces per class, at most MAX_PER_FOUNDER per founder per class, chosen at random.
    k = "all" returns the whole pool (no cap, no randomness)."""
    if k == "all":
        return pool
    rng = np.random.default_rng(seed)
    picked = []
    for c in OUR_CLASSES:
        faces = pool[pool["label"] == c].sample(frac=1, random_state=rng)  # shuffle
        faces = faces[faces.groupby("founder_id").cumcount() < MAX_PER_FOUNDER]
        picked.append(faces.head(k))
    return pd.concat(picked)


def cache_values(labels: pd.Series) -> np.ndarray:
    """One-hot labels, re-weighted so every class carries the same total weight.

    Tip-Adapter ADDS UP the similarities per class. With K faces of every class (K = 1-32)
    that is fair, and this weight is exactly 1 (identical to the paper). With K = "all" the
    pool is 438 neutral vs 69 surprised faces, so the sum would make neutral win every time.
    Weight = (number of faces) / (number of classes x faces of that class): a class-balanced
    sum, i.e. each class's average similarity times the average class size.
    """
    onehot = np.eye(len(OUR_CLASSES))[labels.map(OUR_CLASSES.index)]
    counts = onehot.sum(axis=0)
    weight = len(labels) / (len(OUR_CLASSES) * np.where(counts > 0, counts, 1))
    return onehot * weight


def tip_logits(query, keys, values, zero_shot, alpha, beta):
    """Tip-Adapter's formula: zero-shot score + alpha * affinity x one-hot labels."""
    affinity = np.exp(-beta * (1 - query @ keys.T))
    return zero_shot + alpha * affinity @ values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=VIEWS, default="face", help="which crop features to use")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument(
        "--norm", choices=NORM_MODES, default="none",
        help="identity normalisation of the CACHE comparison (zero-shot part stays raw)",
    )
    args = parser.parse_args()

    val = pd.read_csv(VALIDATION)
    val = val[val["label_source"] == "adjudicated"]
    pool = pd.read_csv(SUPPORT)
    pool = pool[pool["label_source"] == "adjudicated"]

    rows = []
    for name in args.models:
        feats, row_of = load_features(name, args.view)
        sup_pool = pool[pool["face_id"].isin(row_of.index)]
        v = val[val["face_id"].isin(row_of.index)]
        true = v["label"].reset_index(drop=True)
        q_raw = feats[row_of[v["face_id"]].to_numpy()]  # validation features
        zero_shot = 100 * q_raw @ text_features(name).T  # same scores as clip_zeroshot.py
        # The cache compares faces with each other: optionally identity-normalised.
        feats_cache = normalise_features(feats, row_of, args.norm)
        q = feats_cache[row_of[v["face_id"]].to_numpy()]
        pool_counts = sup_pool["label"].value_counts().reindex(OUR_CLASSES).to_dict()
        print(f"{name}, {args.view} view, norm={args.norm}: {len(v)} validation faces, support pool {pool_counts}")

        # K = 0 row first: plain zero-shot, no support faces.
        zs = scores(true, pd.Series([OUR_CLASSES[i] for i in zero_shot.argmax(axis=1)]))
        rows.append(
            {
                "model": name,
                "view": args.view,
                "norm": args.norm,
                "K": 0,
                "alpha": 0,
                "beta": 0,
                "n_draws": 1,
                "macro_F1_mean": zs["macro_F1"],
                "macro_F1_sd": 0.0,
                "support_used": {},
            }
        )

        for k in K_VALUES:
            seeds = [0] if k == "all" else SEEDS  # "all" is the same cache every time
            draws = []
            for seed in seeds:
                sup = draw_support(sup_pool, k, seed)
                keys = feats_cache[row_of[sup["face_id"]].to_numpy()]
                values = cache_values(sup["label"])
                draws.append((sup, keys, values))
            n_used = draws[0][0]["label"].value_counts().reindex(OUR_CLASSES, fill_value=0).to_dict()

            # Score every alpha/beta pair, averaged over the draws.
            for alpha in ALPHAS:
                for beta in BETAS:
                    f1s = []
                    for _, keys, values in draws:
                        logits = tip_logits(q, keys, values, zero_shot, alpha, beta)
                        pred = pd.Series([OUR_CLASSES[i] for i in logits.argmax(axis=1)])
                        f1s.append(scores(true, pred)["macro_F1"])
                    rows.append(
                        {
                            "model": name,
                            "view": args.view,
                            "norm": args.norm,
                            "K": k,
                            "alpha": alpha,
                            "beta": beta,
                            "n_draws": len(draws),
                            "macro_F1_mean": np.mean(f1s),
                            "macro_F1_sd": np.std(f1s),
                            "support_used": n_used,
                        }
                    )

    res = pd.DataFrame(rows)
    suffix = "" if args.norm == "none" else f"_norm-{args.norm}"
    res["K"] = res["K"].astype(str)  # mixes numbers and "all", so store as text
    out = ROOT / "data" / "predictions" / f"tip_adapter_validation_grid_{args.view}{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    show = ["model", "K", "alpha", "beta", "n_draws", "macro_F1_mean", "macro_F1_sd"]
    print(f"\nWith the paper's default alpha=1, beta=5.5 (K=0 = zero-shot), {args.view} view:")
    default = res[
        ((res["alpha"] == DEFAULT_ALPHA) & (res["beta"] == DEFAULT_BETA)) | (res["K"] == "0")
    ]
    print(default[show].round(3).to_string(index=False))

    print("\nBest alpha/beta per model and K (chosen on validation, mean over draws):")
    tuned = res[res["K"] != "0"]
    best = tuned.loc[tuned.groupby(["model", "K"], sort=False)["macro_F1_mean"].idxmax()]
    print(best[show].round(3).to_string(index=False))
    edge = best[
        best["alpha"].isin([min(ALPHAS), max(ALPHAS)]) | best["beta"].isin([min(BETAS), max(BETAS)])
    ]
    if len(edge):
        print(f"  Note: {len(edge)} of these best settings sit on the edge of the grid.")

    print("\nSupport faces actually used per class (first draw):")
    for k in K_VALUES:
        print(f"  K={k}: {res[res['K'] == str(k)]['support_used'].iloc[0]}")
    print(f"\nFull grid saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
