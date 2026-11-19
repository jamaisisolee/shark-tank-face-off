"""Phase 2, steps 2/4/5: Tip-Adapter K-curve, identity normalisation vs controls, ablations.
VALIDATION founders only (NEXT_STEPS.md section 2 and Phase 2; TOP_MARKS_PLAN section 4).

What the plan asks, and how this script does it:
  - Tip-Adapter at K = 1, 4, 8, 16, 32 (10 draws, <= 2 faces per founder per class; rare classes
    may run out -> actual counts saved) and K = all (whole 748-face support pool, one cache).
  - Choose the backbone and alpha/beta on validation: for every backbone x view x norm x K the
    alpha/beta with the best MEAN validation macro-F1 over the 10 draws is selected.
  - Zero-shot part uses the prompts chosen in step 1 (clip_zeroshot.CHOSEN_RECIPE).
  - Extension: identity normalisation of the cache ("founder") vs its controls ("random",
    "global") vs none.
  - Ablations: text only (alpha = 0, i.e. zero-shot) vs cache only vs both; alpha/beta
    sensitivity (the full grid is saved); support from many vs few founders (K = 16 per class
    drawn from 5 / 10 / 20 / all 45 support founders, no per-founder cap).
  - Per-face validation predictions in the shared format for evaluate.py.
Test faces are never touched.

Outputs in data/predictions/phase2/:
    tip_grid.csv             every backbone/view/norm/K/alpha/beta: mean and sd over draws
    tip_selected.csv         chosen alpha/beta per backbone/view/norm/K (+ per-class F1, counts)
    tip_ablation_parts.csv   text only / cache only / both, per backbone/view/norm/K
    tip_ablation_founders.csv  K = 16 from few vs many founders
    preds_tip_adapter.csv    validation predictions (shared format + norm column), chosen alpha/beta

Usage (from the repository root):
    uv run scripts/phase2_tip_adapter.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from calibrate import macro_f1  # noqa: E402
from clip_features import MODELS, ROOT, VIEWS, load_features  # noqa: E402
from clip_tip_adapter import ALPHAS, BETAS, K_VALUES, SEEDS, SUPPORT, cache_values, draw_support  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, text_features  # noqa: E402
from identity_norm import NORM_MODES, normalise_features  # noqa: E402

OUT = ROOT / "data" / "predictions" / "phase2"
FOUNDER_COUNTS = [5, 10, 20, 45]  # "support from many vs few founders"
FOUNDER_K = 16


def f1_per_class(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for c, name in enumerate(OUR_CLASSES):
        tp = np.sum((y == c) & (pred == c))
        p, r = np.sum(pred == c), np.sum(y == c)
        prec, rec = (tp / p if p else 0.0), (tp / r if r else 0.0)
        out[f"F1_{name}"] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return out


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    idx = {c: i for i, c in enumerate(OUR_CLASSES)}
    val, pool = pd.read_csv(VALIDATION), pd.read_csv(SUPPORT)
    y = val["label"].map(idx).to_numpy()

    grid_rows, sel_rows, part_rows, found_rows, pred_frames = [], [], [], [], []
    for backbone in MODELS:
        txt = text_features(backbone)  # chosen prompts (step 1)
        for view in VIEWS:
            feats, row_of = load_features(backbone, view)
            zs = 100 * feats[row_of[val["face_id"]].to_numpy()] @ txt.T  # text-only part
            for norm in NORM_MODES:
                fc = normalise_features(feats, row_of, norm)  # cache features
                q = fc[row_of[val["face_id"]].to_numpy()]
                for k in K_VALUES:
                    seeds = [0] if k == "all" else list(SEEDS)
                    draws = []
                    for seed in seeds:
                        sup = draw_support(pool, k, seed)
                        draws.append((seed, sup, fc[row_of[sup["face_id"]].to_numpy()], cache_values(sup["label"])))
                    counts = draws[0][1]["label"].value_counts().reindex(OUR_CLASSES, fill_value=0).to_dict()
                    # affinity depends on beta only: compute once per beta and draw
                    best = None
                    for beta in BETAS:
                        cache = [np.exp(-beta * (1 - q @ keys.T)) @ vals for _, _, keys, vals in draws]
                        # cache-only ablation (no text): one score per beta
                        co = [macro_f1(y, c.argmax(axis=1)) for c in cache]
                        part_rows.append({"backbone": backbone, "view": view, "norm": norm, "K": str(k),
                                          "part": "cache_only", "alpha": np.nan, "beta": beta,
                                          "macro_F1_mean": np.mean(co), "macro_F1_sd": np.std(co)})
                        for alpha in ALPHAS:
                            f1s = [macro_f1(y, (zs + alpha * c).argmax(axis=1)) for c in cache]
                            r = {"backbone": backbone, "view": view, "norm": norm, "K": str(k), "alpha": alpha,
                                 "beta": beta, "n_draws": len(draws), "macro_F1_mean": np.mean(f1s),
                                 "macro_F1_sd": np.std(f1s)}
                            grid_rows.append(r)
                            if best is None or r["macro_F1_mean"] > best["macro_F1_mean"]:
                                best = r
                    # predictions + per-class F1 at the chosen alpha/beta
                    pcf = []
                    for seed, _, keys, vals in draws:
                        logits = zs + best["alpha"] * (np.exp(-best["beta"] * (1 - q @ keys.T)) @ vals)
                        pred = logits.argmax(axis=1)
                        pcf.append(f1_per_class(y, pred))
                        probs = softmax(logits)
                        df = pd.DataFrame({"face_id": val["face_id"], "view": view, "method": "tip_adapter",
                                           "norm": norm, "backbone": backbone, "K": str(k), "seed": seed})
                        for i, c in enumerate(OUR_CLASSES):
                            df[f"p_{c}"] = probs[:, i]
                        df["pred"] = [OUR_CLASSES[i] for i in pred]
                        pred_frames.append(df)
                    sel_rows.append({**best, **{f"{kk}_mean": np.mean([d[kk] for d in pcf]) for kk in pcf[0]},
                                     "support_used": counts})
                print(f"{backbone} {view} {norm}: done", flush=True)

            # text-only reference (alpha = 0): the zero-shot score with the chosen prompts
            part_rows.append({"backbone": backbone, "view": view, "norm": "none", "K": "0", "part": "text_only",
                              "alpha": 0.0, "beta": np.nan, "macro_F1_mean": macro_f1(y, zs.argmax(axis=1)),
                              "macro_F1_sd": 0.0})

            # many vs few founders (raw features, K = 16, chosen alpha/beta for K = 16, norm none)
            b16 = next(r for r in sel_rows if r["backbone"] == backbone and r["view"] == view
                       and r["norm"] == "none" and r["K"] == str(FOUNDER_K))
            founders = np.array(sorted(pool["founder_id"].astype(str).unique()))
            q = feats[row_of[val["face_id"]].to_numpy()]
            for nf in FOUNDER_COUNTS:
                f1s, used = [], []
                for seed in SEEDS:
                    rng = np.random.default_rng(1000 + seed)
                    keep = rng.choice(founders, size=min(nf, len(founders)), replace=False)
                    sub = pool[pool["founder_id"].astype(str).isin(keep)]
                    sup = pd.concat([g.sample(min(FOUNDER_K, len(g)), random_state=rng) for _, g in sub.groupby("label")])
                    keys, vals = feats[row_of[sup["face_id"]].to_numpy()], cache_values(sup["label"])
                    logits = zs + b16["alpha"] * (np.exp(-b16["beta"] * (1 - q @ keys.T)) @ vals)
                    f1s.append(macro_f1(y, logits.argmax(axis=1)))
                    used.append(len(sup))
                found_rows.append({"backbone": backbone, "view": view, "n_founders": nf, "K": FOUNDER_K,
                                   "alpha": b16["alpha"], "beta": b16["beta"], "faces_used_mean": np.mean(used),
                                   "macro_F1_mean": np.mean(f1s), "macro_F1_sd": np.std(f1s)})

    # both = the selected Tip-Adapter rows; add them to the parts table for one place to compare
    sel = pd.DataFrame(sel_rows)
    for _, r in sel.iterrows():
        part_rows.append({"backbone": r.backbone, "view": r.view, "norm": r.norm, "K": r.K, "part": "both",
                          "alpha": r.alpha, "beta": r.beta, "macro_F1_mean": r.macro_F1_mean,
                          "macro_F1_sd": r.macro_F1_sd})
    pd.DataFrame(grid_rows).to_csv(OUT / "tip_grid.csv", index=False)
    sel.to_csv(OUT / "tip_selected.csv", index=False)
    parts = pd.DataFrame(part_rows)
    parts.to_csv(OUT / "tip_ablation_parts.csv", index=False)
    pd.DataFrame(found_rows).to_csv(OUT / "tip_ablation_founders.csv", index=False)
    pd.concat(pred_frames).to_csv(OUT / "preds_tip_adapter.csv", index=False)

    # ---------- summary ----------
    pd.set_option("display.width", 200)
    kord = [str(k) for k in K_VALUES]
    for view in VIEWS:
        print(f"\n=== Tip-Adapter K-curve, {view} view: mean validation macro-F1 over draws (chosen alpha/beta) ===")
        for backbone in MODELS:
            t = sel[(sel.backbone == backbone) & (sel.view == view)].pivot(index="K", columns="norm", values="macro_F1_mean")
            sd = sel[(sel.backbone == backbone) & (sel.view == view) & (sel.norm == "none")].set_index("K")["macro_F1_sd"]
            t = t.reindex(kord)[NORM_MODES].assign(sd_none=sd.reindex(kord))
            zs0 = parts[(parts.part == "text_only") & (parts.backbone == backbone) & (parts.view == view)].macro_F1_mean.iloc[0]
            print(f"{backbone} (zero-shot with chosen prompts = {zs0:.3f})")
            print(t.round(3).to_string())
    print("\n=== Ablation: text only vs cache only (best beta) vs both, norm none, face view ===")
    co = parts[(parts.part == "cache_only") & (parts.view == "face")]
    co = co.loc[co.groupby(["backbone", "norm", "K"]).macro_F1_mean.idxmax()]
    for backbone in MODELS:
        b = sel[(sel.backbone == backbone) & (sel.view == "face") & (sel.norm == "none")].set_index("K").macro_F1_mean
        c = co[(co.backbone == backbone) & (co.norm == "none")].set_index("K").macro_F1_mean
        f = co[(co.backbone == backbone) & (co.norm == "founder")].set_index("K").macro_F1_mean
        print(f"{backbone}:")
        print(pd.DataFrame({"cache_only": c, "cache_only_founder_norm": f, "both": b}).reindex(kord).round(3).to_string())
    print("\n=== Ablation: support from few vs many founders (K = 16, face view) ===")
    fr = pd.DataFrame(found_rows)
    print(fr[fr.view == "face"][["backbone", "n_founders", "faces_used_mean", "macro_F1_mean", "macro_F1_sd"]].round(3).to_string(index=False))
    print(f"\nSaved tables and predictions to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
