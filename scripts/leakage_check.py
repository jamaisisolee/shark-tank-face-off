"""Leakage check (H1c): how much does letting the same founder appear in training and
evaluation inflate the score?

Runs the same method with the same settings on two splits of the same 1,248 faces
(support pool 748 + validation 500; the test set is never touched):

  person-disjoint  the real split: support founders ≠ validation founders
  random           faces shuffled into a 748 / 500 split with the same class counts as
                   validation, so most founders end up on both sides

Each of the --seeds draws uses its own support draw and, for the random split, its own
shuffle. The gap between the two macro-F1 scores is the leakage effect.

Models: Tip-Adapter (main) and the linear probe. Zero-shot CLIP and EmoNet never see our
labelled faces, so leakage cannot affect them and they are not run here.

    uv run python scripts/leakage_check.py --model ViT-B-16 --K 16
    uv run python scripts/leakage_check.py --model ViT-B-16 --K all --alpha 2 --beta 5.5
    uv run python scripts/leakage_check.py --synthetic      # test without CLIP features
    uv run python scripts/leakage_check.py --K all --norm founder          # B2.7
    uv run python scripts/leakage_check.py --K all --norm founder --tip-gate --methods tip_adapter

--norm applies identity normalisation (identity_norm.py) as linear_probe.py does: normalise, then
standardise for the probe; for Tip-Adapter only the cache comparison is normalised and the
zero-shot part stays raw, as in clip_tip_adapter.py. The founder means come from unlabelled faces,
so no label crosses the split. --tip-gate takes Tip-Adapter's alpha / beta per K from the GATE
selection (reproduced in results/tables/phase4/memory_validation_none_founder.csv; none and
founder only) instead of --alpha / --beta.

Use the settings chosen at the GATE (EXECUTION_PLAN.md) for the reported run.
Writes data/results/leakage/<run>.csv (one row per method, split and seed) and <run>.md.
<run> = <model>_<view>_K<K>_a<alpha>_b<beta> (or _gate), plus _<norm> unless --norm none.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clip_tip_adapter import MAX_PER_FOUNDER, cache_values, draw_support, tip_logits  # noqa: E402
from identity_norm import NORM_MODES, normalise_features  # noqa: E402
from linear_probe import fit_logreg  # noqa: E402
from predictions import CLASSES, ROOT, macro_f1, to_md  # noqa: E402

FOUR = ROOT / "annotations" / "four_class"
FEATURES = ROOT / "data" / "features"
OUT = ROOT / "data" / "results" / "leakage"
GATE_TIP = ROOT / "results" / "tables" / "phase4" / "memory_validation_none_founder.csv"


# ---------------------------------------------------------------- data
def load_faces() -> tuple[pd.DataFrame, pd.DataFrame]:
    sup = pd.read_csv(FOUR / "support_pool.csv")
    val = pd.read_csv(FOUR / "validation.csv")
    return sup, val


def random_split(sup, val, seed):
    """Shuffle all faces into support / eval with the real split's eval class counts."""
    pool = pd.concat([sup, val], ignore_index=True)
    rng = np.random.default_rng(1000 + seed)
    eval_ids = []
    for c, n in val["label"].value_counts().items():
        ids = pool.loc[pool["label"] == c, "face_id"].to_numpy()
        eval_ids += list(rng.choice(ids, n, replace=False))
    is_eval = pool["face_id"].isin(eval_ids)
    return pool[~is_eval].reset_index(drop=True), pool[is_eval].reset_index(drop=True)


def load_features(model, view, faces, norm="none"):
    """CLIP features for every face in `faces`: raw (unit length, for zero-shot), normalised
    (unit length, for the Tip-Adapter cache) and normalised + standardised (for the probe)."""
    for name in (f"clip_{model}_{view}", f"clip_{model}" if view == "face" else None):
        if name and (FEATURES / f"{name}.npy").exists():
            feats = np.load(FEATURES / f"{name}.npy")
            row_of = pd.read_csv(FEATURES / f"{name}_index.csv").set_index("face_id")["row"]
            missing = set(faces["face_id"]) - set(row_of.index)
            if missing:
                raise SystemExit(f"{len(missing)} faces have no {name} features")
            normed = normalise_features(feats, row_of, norm)
            # The probe uses standardised features, as in linear_probe.py: mean and SD from
            # every face that is not validation or test (no labels used), same for both splits.
            val_test = set(pd.read_csv(FOUR / "validation.csv")["face_id"]) | set(
                pd.concat([pd.read_csv(FOUR / f) for f in ("test_round1_random.csv", "test_targeted.csv")])["face_id"])
            fit = row_of[~row_of.index.isin(val_test)].to_numpy()
            mu, sd = normed[fit].mean(axis=0), normed[fit].std(axis=0) + 1e-6
            raw = {f: feats[row_of[f]] for f in faces["face_id"]}
            cache = {f: normed[row_of[f]] for f in faces["face_id"]}
            std = {f: (normed[row_of[f]] - mu) / sd for f in faces["face_id"]}
            return raw, cache, std
    raise SystemExit(f"no features for {model} / {view} in {FEATURES.relative_to(ROOT)}; "
                     "run scripts/clip_features.py first, or use --synthetic")


def synthetic_features(faces, dim=64, seed=0):
    """Fake features for testing the script only. Mimics how leakage arises: a weak
    shared class signal, a founder's identity, and a strong 'this person making this
    expression' signal (near-duplicate frames). Only a split that shares founders can
    use the last one, so the random split should score clearly higher."""
    rng = np.random.default_rng(seed)
    cls = {c: rng.normal(size=dim) for c in CLASSES}
    who = {f: rng.normal(size=dim) for f in faces["founder_id"].unique()}
    pairs = {p: rng.normal(size=dim) for p in set(zip(faces["founder_id"], faces["label"]))}
    feats = {}
    for r in faces.itertuples():
        v = (0.35 * cls[r.label] + 1.0 * who[r.founder_id]
             + 1.2 * pairs[(r.founder_id, r.label)] + 1.2 * rng.normal(size=dim))
        feats[r.face_id] = v / np.linalg.norm(v)
    return feats


# ---------------------------------------------------------------- methods
# Both methods use Cecilia's code (clip_tip_adapter.py, linear_probe.py), so the numbers
# are directly comparable with the main results: class-balanced cache values for
# Tip-Adapter, and the probe alone (no zero-shot mix), class-weighted only for K = all.
def run_once(method, support, evalset, feats, probe_feats, zs_eval, k, alpha, beta, lam, seed):
    cache = support if k == "all" else draw_support(support, int(k), seed)
    keys = np.stack([feats[f] for f in cache["face_id"]])
    labels = cache["label"].map(CLASSES.index).to_numpy()
    if method == "linear_probe":
        feats = probe_feats
        keys = np.stack([feats[f] for f in cache["face_id"]])
    q = np.stack([feats[f] for f in evalset["face_id"]])
    if method == "tip_adapter":
        logits = tip_logits(q, keys, cache_values(cache["label"]), zs_eval(evalset), alpha, beta)
    else:
        W, b = fit_logreg(keys, labels, lam, balanced=(k == "all"))
        logits = q @ W + b
    pred = [CLASSES[i] for i in logits.argmax(axis=1)]
    shared = evalset["founder_id"].isin(set(cache["founder_id"])).mean()
    return macro_f1(evalset["label"], pred), shared, len(cache)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ViT-B-16", choices=["RN50", "ViT-B-16"])
    ap.add_argument("--view", default="face", choices=["face", "wide"])
    ap.add_argument("--K", default="16", help="faces per class in the cache, or 'all'")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=5.5)
    ap.add_argument("--lam", type=float, default=0.1, help="probe L2 strength (Cecilia's best at K = 16 and all)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=["tip_adapter", "linear_probe"],
                    choices=["tip_adapter", "linear_probe"])
    ap.add_argument("--synthetic", action="store_true", help="fake features, to test the script")
    ap.add_argument("--norm", default="none", choices=NORM_MODES, help="identity normalisation (B2.7)")
    ap.add_argument("--tip-gate", action="store_true", help="Tip-Adapter alpha / beta from the GATE selection")
    args = ap.parse_args()
    if args.tip_gate:
        g = pd.read_csv(GATE_TIP, dtype={"K": str})
        g = g[(g["vote"] == "exp") & (g["variant"] == args.norm) & (g["K"] == args.K)]
        if len(g) != 1:
            raise SystemExit(f"no GATE Tip-Adapter selection for norm={args.norm}, K={args.K} in {GATE_TIP.name}")
        args.alpha, args.beta = float(g["alpha"].iloc[0]), float(g["beta"].iloc[0])

    sup, val = load_faces()
    faces = pd.concat([sup, val], ignore_index=True)
    if args.synthetic:
        feats = probe_feats = synthetic_features(faces)
        zs_eval = lambda e: np.zeros((len(e), len(CLASSES)))  # noqa: E731  no text model
        run = f"SYNTHETIC_K{args.K}"
    else:
        from clip_zeroshot import text_features
        raw, feats, probe_feats = load_features(args.model, args.view, faces, args.norm)
        txt = text_features(args.model)
        zs_eval = lambda e: 100 * np.stack([raw[f] for f in e["face_id"]]) @ txt.T  # noqa: E731
        run = f"{args.model}_{args.view}_K{args.K}_" + ("gate" if args.tip_gate else f"a{args.alpha:g}_b{args.beta:g}")
        run += "" if args.norm == "none" else f"_{args.norm}"

    rows = []
    for seed in range(args.seeds):
        splits = {"person_disjoint": (sup, val), "random": random_split(sup, val, seed)}
        for split, (s, e) in splits.items():
            for m in args.methods:
                f1, shared, n_cache = run_once(m, s, e, feats, probe_feats, zs_eval, args.K, args.alpha, args.beta, args.lam, seed)
                rows.append({"method": m, "split": split, "seed": seed, "macro_F1": f1,
                             "eval_faces_with_founder_in_cache": shared, "cache_size": n_cache})
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f"{run}.csv", index=False)

    summary = []
    for m, g in d.groupby("method", sort=False):
        pdj, rnd = (g[g["split"] == s] for s in ("person_disjoint", "random"))
        gap = rnd["macro_F1"].to_numpy() - pdj["macro_F1"].to_numpy()  # paired by seed
        summary.append({
            "method": m,
            "person-disjoint F1": f"{pdj['macro_F1'].mean():.3f} ± {pdj['macro_F1'].std():.3f}",
            "random split F1": f"{rnd['macro_F1'].mean():.3f} ± {rnd['macro_F1'].std():.3f}",
            "inflation (F1 points)": f"{100 * gap.mean():+.1f} ± {100 * gap.std(ddof=1):.1f}",
            "eval faces whose founder is in cache (random)": f"{rnd['eval_faces_with_founder_in_cache'].mean():.0%}",
            "cache size": int(g["cache_size"].iloc[0]),
        })
    note = (f"Identity normalisation: {args.norm}. "
            f"K = {args.K} per class (max {MAX_PER_FOUNDER} per founder per class unless K = all), "
            f"Tip-Adapter alpha = {args.alpha:g}, beta = {args.beta:g}{' (GATE selection)' if args.tip_gate else ''}; probe lam = {args.lam:g}; {args.seeds} seeds, "
            f"{args.model} {args.view} features. Evaluated on the 500 validation-sized set; "
            "test faces are never used.")
    if args.synthetic:
        note = "SYNTHETIC FEATURES: tests the script only, the numbers mean nothing. " + note
    md = f"# Leakage check: {run}\n\n{note}\n\n{to_md(pd.DataFrame(summary))}\n"
    (OUT / f"{run}.md").write_text(md)
    print(md)
    print(f"wrote {(OUT / run).relative_to(ROOT)}.csv and .md")


if __name__ == "__main__":
    main()
