"""Phase 2 ablation "support from many vs few founders" (TOP_MARKS_PLAN section 4:
"Is the cache learning identity?"), on the CACHE ONLY (no text part).

Why cache only: in full Tip-Adapter with the tuned prompts the best alpha is ~0, i.e. the cache
is switched off, so the number of support founders cannot matter there (first attempt in
phase2_tip_adapter.py showed identical scores). The cache-only classifier is where the support
faces actually decide the prediction.

Design: K = 16 faces per class drawn from 5 / 10 / 20 / all 45 support founders (no per-founder
cap; with few founders a class may have fewer than 16 faces -> the real number is reported),
10 draws each. Raw features vs identity-normalised ("founder") features. beta chosen on
validation per setting (best mean over draws). Test faces are never touched.

If the cache learns identity, few founders should hurt more for RAW features than for
identity-normalised features.

Output: data/predictions/phase2/cache_founders_ablation.csv

Usage (from the repository root):
    uv run scripts/phase2_founders.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from calibrate import macro_f1  # noqa: E402
from clip_features import MODELS, ROOT, load_features  # noqa: E402
from clip_tip_adapter import BETAS, SEEDS, SUPPORT, cache_values  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION  # noqa: E402
from identity_norm import normalise_features  # noqa: E402

FOUNDER_COUNTS = [5, 10, 20, 45]
K = 16
BETAS_WIDE = [0.25, 0.5] + list(BETAS)  # the extension preferred the smallest beta before


def main() -> None:
    idx = {c: i for i, c in enumerate(OUR_CLASSES)}
    val, pool = pd.read_csv(VALIDATION), pd.read_csv(SUPPORT)
    y = val["label"].map(idx).to_numpy()
    founders = np.array(sorted(pool["founder_id"].astype(str).unique()))
    rows = []
    for backbone in MODELS:
        feats, row_of = load_features(backbone, "face")
        for norm in ["none", "founder"]:
            fc = normalise_features(feats, row_of, norm)
            q = fc[row_of[val["face_id"]].to_numpy()]
            for nf in FOUNDER_COUNTS:
                draws = []
                for seed in SEEDS:
                    rng = np.random.default_rng(1000 + seed)
                    keep = rng.choice(founders, size=min(nf, len(founders)), replace=False)
                    sub = pool[pool["founder_id"].astype(str).isin(keep)]
                    sup = pd.concat([g.sample(min(K, len(g)), random_state=rng) for _, g in sub.groupby("label")])
                    draws.append((fc[row_of[sup["face_id"]].to_numpy()], cache_values(sup["label"]), len(sup),
                                  sup["label"].nunique()))
                best = None
                for beta in BETAS_WIDE:
                    f1s = [macro_f1(y, (np.exp(-beta * (1 - q @ keys.T)) @ vals).argmax(axis=1))
                           for keys, vals, _, _ in draws]
                    if best is None or np.mean(f1s) > best[1]:
                        best = (beta, np.mean(f1s), np.std(f1s))
                rows.append({"backbone": backbone, "norm": norm, "n_founders": nf, "K": K,
                             "faces_used_mean": np.mean([d[2] for d in draws]),
                             "classes_present_min": min(d[3] for d in draws),
                             "beta": best[0], "macro_F1_mean": best[1], "macro_F1_sd": best[2]})
            print(f"{backbone} {norm}: done", flush=True)
    res = pd.DataFrame(rows)
    out = ROOT / "data" / "predictions" / "phase2" / "cache_founders_ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    print("\nCache only, K = 16 per class, support from few vs many founders (validation macro-F1):")
    print(res.pivot_table(index=["backbone", "n_founders"], columns="norm", values="macro_F1_mean").round(3).to_string())
    print("\n" + res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
