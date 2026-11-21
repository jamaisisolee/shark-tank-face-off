"""Clean model selection and combination ("stacking") of zero-shot CLIP, EmoNet and the
linear probe, choosing EVERYTHING on the support faces only.

Why: until now settings were picked on the 500 validation faces, which makes validation
scores optimistic, and the probe could not be combined with the others (it was trained on
the support faces, so tuning a combination on those same faces would be circular).

Protocol
1. Founder-grouped cross-validation on the 748 support faces: the 45 support founders are
   split into 5 folds; a probe trained on 4 folds predicts the 5th, so every support face gets
   a prediction from a probe that never saw that PERSON. Repeated 3 times with different
   splits (5 folds x 3 repeats) and averaged, to reduce noise.
2. Probe settings (backbone, face or face+wide features, identity normalisation, mirror
   augmentation, L2 strength) are chosen by this cross-validated macro-F1.
3. Combination: a small logistic regression on the log-probabilities of the chosen inputs
   (zero-shot CLIP, EmoNet, probe), with class weights. It learns how much to trust each model
   and a per-class correction. Fitted on the support faces (probe inputs = the out-of-fold
   predictions from step 1), and judged by founder-grouped cross-validation as well.
4. The candidate with the best cross-validated macro-F1 is selected. Only then is the
   VALIDATION set scored, once, as an honest check. Test faces are never scored.

Zero-shot CLIP and EmoNet never saw any of our labels, so their support predictions are
already "out of sample". Standardising features uses no labels and no validation/test faces.

Outputs (data/predictions/):
    fusion_cv_probe.csv         every probe setting with its cross-validated macro-F1
    fusion_cv_candidates.csv    every combination with CV macro-F1 (and validation, for info)
    fusion_selected.csv         predictions of the selected pipeline for ALL crops
                                (shared format; test faces included but not scored here)

Usage (from the repository root; needs the features with and without --tta flip):
    uv run scripts/fusion.py
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from calibrate import macro_f1  # noqa: E402
from clip_features import ROOT, load_features  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, text_features  # noqa: E402
from emonet_map import map_to_four  # noqa: E402
from identity_norm import normalise_features  # noqa: E402
from linear_probe import TEST_FILES, fit_logreg, log_softmax  # noqa: E402

SUPPORT = ROOT / "annotations" / "four_class" / "support_pool.csv"
PRED_DIR = ROOT / "data" / "predictions"
BACKBONES = ["RN50", "ViT-B-16"]
TTAS = ["none", "flip"]
PROBE_FEATS = ["face", "face+wide"]
NORMS = ["none", "founder"]
LAMS = [1e-2, 1e-1, 1.0]
STACK_LAMS = [1e-2, 1e-1]
N_FOLDS, N_REPEATS = 5, 3
LOGP_FLOOR = -10.0  # EmoNet gives probabilities like 1e-12; cap log-probabilities at -10

DATA: dict = {}  # filled in main(), shared with worker processes (fork)


def folds(founders: np.ndarray, seed: int) -> list[np.ndarray]:
    """Split the unique founders into N_FOLDS groups at random."""
    uniq = np.random.default_rng(seed).permutation(np.unique(founders))
    return np.array_split(uniq, N_FOLDS)


def cv_logp(x: np.ndarray, y: np.ndarray, founders: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """Founder-grouped CV of a class-weighted logistic regression.
    Returns the out-of-fold log-probabilities (averaged over repeats) and the mean macro-F1."""
    lps, f1s = [], []
    for rep in range(N_REPEATS):
        oof = np.zeros((len(y), len(OUR_CLASSES)))
        for fold in folds(founders, rep):
            test = np.isin(founders, fold)
            w, b = fit_logreg(x[~test], y[~test], lam, balanced=True)
            oof[test] = log_softmax(x[test] @ w + b)
        lps.append(oof)
        f1s.append(macro_f1(y, oof.argmax(axis=1)))
    return np.mean(lps, axis=0), float(np.mean(f1s))


BIAS_GRID = np.arange(-6.0, 3.01, 0.5)  # per-class corrections tried (neutral stays 0)


def fit_bias(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-class correction maximising macro-F1 (same idea as calibrate.py).

    Coordinate search: improve one class's correction at a time over BIAS_GRID, repeat until
    nothing changes (max 6 sweeps). ~35x faster than trying every combination, which matters
    because this runs inside every cross-validation fold."""
    b = np.zeros(len(OUR_CLASSES))

    def key(v):  # higher macro-F1 first; on ties prefer the smaller correction
        return (round(macro_f1(y, (scores + v).argmax(axis=1)), 6), -np.abs(v).sum())

    best_key = key(b)
    for _ in range(6):
        changed = False
        for c in range(1, len(OUR_CLASSES)):  # neutral (0) stays 0
            for g in BIAS_GRID:
                trial = b.copy()
                trial[c] = g
                k = key(trial)
                if k > best_key:
                    b, best_key, changed = trial, k, True
        if not changed:
            break
    return b


def fit_method(mode: str, lam, parts: list, y: np.ndarray) -> dict:
    """Fit one way of combining the input log-probabilities (see step 3 in main)."""
    if mode == "avg+bias":
        return {"bias": fit_bias(np.mean(parts, axis=0), y)}
    w, b = fit_logreg(np.hstack(parts), y, lam, balanced=True)
    params = {"w": w, "b": b, "bias": np.zeros(len(OUR_CLASSES))}
    if mode == "stack+bias":
        params["bias"] = fit_bias(log_softmax(np.hstack(parts) @ w + b), y)
    return params


def apply_method(mode: str, params: dict, parts: list) -> np.ndarray:
    if mode == "avg+bias":
        return np.mean(parts, axis=0) + params["bias"]
    return log_softmax(np.hstack(parts) @ params["w"] + params["b"]) + params["bias"]


def cv_method(mode: str, lam, parts: list, y: np.ndarray, founders: np.ndarray) -> float:
    """Founder-grouped CV macro-F1 of one way of combining (mean over repeats)."""
    f1s = []
    for rep in range(N_REPEATS):
        pred = np.zeros(len(y), dtype=int)
        for fold in folds(founders, rep):
            test = np.isin(founders, fold)
            params = fit_method(mode, lam, [q[~test] for q in parts], y[~test])
            pred[test] = apply_method(mode, params, [q[test] for q in parts]).argmax(axis=1)
        f1s.append(macro_f1(y, pred))
    return float(np.mean(f1s))


def probe_x(backbone: str, feats: str, norm: str, tta: str) -> np.ndarray:
    """Standardised (and optionally identity-normalised) features for ALL crops."""
    views = feats.split("+")
    return np.hstack([DATA["x"][(backbone, v, norm, tta)] for v in views])


def run_probe_config(cfg: tuple) -> dict:
    backbone, feats, norm, tta, lam = cfg
    x = probe_x(backbone, feats, norm, tta)
    lp, f1 = cv_logp(x[DATA["sup_rows"]], DATA["y_sup"], DATA["sup_founders"], lam)
    return {"backbone": backbone, "feats": feats, "norm": norm, "tta": tta, "lam": lam,
            "cv_macro_F1": f1, "_oof": lp}


def main() -> None:
    global TTAS, LAMS, N_REPEATS, BACKBONES
    # Post-GATE option (20 Nov): --backbones RN50 ViT-B-16 ViT-L-14 --tag _vitl writes
    # fusion_*_vitl.* files, so the frozen GATE outputs are never overwritten.
    tag = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
    if "--backbones" in sys.argv:
        i = sys.argv.index("--backbones") + 1
        BACKBONES = []
        while i < len(sys.argv) and not sys.argv[i].startswith("--"):
            BACKBONES.append(sys.argv[i]); i += 1
    print(f"Backbones: {BACKBONES}, output tag: {tag!r}")
    if "--quick" in sys.argv:  # smoke test: no mirror features needed, few settings
        TTAS, LAMS, N_REPEATS = ["none"], [1e-1], 1
        print("QUICK MODE (smoke test only)")
    idx = {c: i for i, c in enumerate(OUR_CLASSES)}
    sup, val = pd.read_csv(SUPPORT), pd.read_csv(VALIDATION)
    test_ids = set(pd.concat([pd.read_csv(f) for f in TEST_FILES])["face_id"])
    y_sup, y_val = sup["label"].map(idx).to_numpy(), val["label"].map(idx).to_numpy()

    # ---------- load every input once ----------
    print("Loading features...", flush=True)
    _, row_of = load_features("RN50", "face")
    all_ids = row_of.index.to_numpy()
    fit_rows = row_of[~row_of.index.isin(set(val["face_id"]) | test_ids)].to_numpy()
    DATA.update(sup_rows=row_of[sup["face_id"]].to_numpy(), y_sup=y_sup,
                sup_founders=sup["founder_id"].astype(str).to_numpy(), x={})
    zs = {}
    for backbone in BACKBONES:
        txt = text_features(backbone)
        for view, tta in itertools.product(["face", "wide"], TTAS):
            feats, r = load_features(backbone, view, tta)
            assert (r.index == row_of.index).all(), "feature files are not in the same face order"
            zs[(backbone, view, tta)] = np.maximum(log_softmax(100 * feats @ txt.T), LOGP_FLOOR)
            for norm in NORMS:
                xn = normalise_features(feats, r, norm)
                mu, sd = xn[fit_rows].mean(axis=0), xn[fit_rows].std(axis=0) + 1e-6
                DATA["x"][(backbone, view, norm, tta)] = ((xn - mu) / sd).astype(np.float32)
    emo = {}
    for tta, f in [("none", "emonet_8.csv"), ("flip", "emonet_8_flip.csv")][: len(TTAS)]:
        p4 = map_to_four(pd.read_csv(PRED_DIR / f)).set_index("face_id").reindex(all_ids)
        emo[tta] = np.maximum(np.log(p4[[f"p_{c}" for c in OUR_CLASSES]].to_numpy() + 1e-12), LOGP_FLOOR)

    # ---------- 1+2. probe settings by founder-grouped CV ----------
    cfgs = list(itertools.product(BACKBONES, PROBE_FEATS, NORMS, TTAS, LAMS))
    print(f"Cross-validating {len(cfgs)} probe settings ({N_FOLDS} folds x {N_REPEATS} repeats)...", flush=True)
    # One after another (parallel worker processes can freeze once PyTorch is loaded);
    # PyTorch itself uses all CPUs of the job for each fit.
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    res = []
    for i, cfg in enumerate(cfgs, 1):
        res.append(run_probe_config(cfg))
        print(f"  probe settings done: {i}/{len(cfgs)}  (CV macro-F1 {res[-1]['cv_macro_F1']:.3f}: {cfg})", flush=True)
    probe_tab = pd.DataFrame([{k: v for k, v in r.items() if k != "_oof"} for r in res])
    probe_tab = probe_tab.sort_values("cv_macro_F1", ascending=False)
    probe_tab.to_csv(PRED_DIR / f"fusion_cv_probe{tag}.csv", index=False)
    print("\nTop probe settings (cross-validated on support):")
    print(probe_tab.head(8).round(3).to_string(index=False))
    best = max(res, key=lambda r: r["cv_macro_F1"])
    best_cfg = (best["backbone"], best["feats"], best["norm"], best["tta"], best["lam"])
    # Effect of each choice (best CV score with / without), useful for the ablation table
    print("\nBest CV macro-F1 per choice:")
    for col in ["backbone", "feats", "norm", "tta"]:
        print(f"  {col:8s}", probe_tab.groupby(col)["cv_macro_F1"].max().round(3).to_dict())

    # Probe refitted on ALL support faces -> predictions for every crop (validation, test, ...)
    x_best = probe_x(*best_cfg[:4])
    w, b = fit_logreg(x_best[DATA["sup_rows"]], y_sup, best_cfg[4], balanced=True)
    probe_all = log_softmax(x_best @ w + b)
    probe_sup = best["_oof"]  # out-of-fold, so it can be stacked without circularity

    # ---------- 3. candidate combinations, each judged by CV on support ----------
    sup_rows, val_rows = DATA["sup_rows"], row_of[val["face_id"]].to_numpy()
    inputs = {f"zs:{bb}/{v}/{t}": (z[sup_rows], z) for (bb, v, t), z in zs.items()}
    inputs.update({f"emonet/{t}": (e[sup_rows], e) for t, e in emo.items()})
    inputs["probe"] = (probe_sup, probe_all)
    zs_names = [k for k in inputs if k.startswith("zs:")]
    emo_names = [k for k in inputs if k.startswith("emonet")]
    combos = ([[z] for z in zs_names] + [[e] for e in emo_names] + [["probe"]]
              + [[z, e] for z in zs_names for e in emo_names] + [["probe", z] for z in zs_names]
              + [["probe", e] for e in emo_names] + [["probe", z, e] for z in zs_names for e in emo_names])
    # Three ways to combine, all with parameters fitted on support (inside each CV fold):
    #   avg+bias   : equal-weight average of log-probabilities + per-class correction (macro-F1)
    #   stack      : logistic regression on the log-probabilities (learned weights, class weights)
    #   stack+bias : stack, then a per-class correction that maximises macro-F1
    methods = [("avg+bias", None)] + [(m, lam) for m in ["stack", "stack+bias"] for lam in STACK_LAMS]
    n_cand = len(combos) * len(methods)
    print(f"\nCross-validating {n_cand} candidates ({len(combos)} input sets x {len(methods)} ways)...", flush=True)
    rows, k = [], 0
    for combo in combos:
        parts_sup = [inputs[n][0] for n in combo]
        for mode, lam in methods:
            f1 = cv_method(mode, lam, parts_sup, y_sup, DATA["sup_founders"])
            rows.append({"inputs": " + ".join(combo), "mode": mode, "lam": lam, "cv_macro_F1": f1})
            k += 1
            if k % 25 == 0:
                print(f"  candidates done: {k}/{n_cand}", flush=True)
    cand = pd.DataFrame(rows)

    # Validation score of every candidate, FOR INFORMATION ONLY (selection uses cv_macro_F1)
    val_f1 = []
    for _, r in cand.iterrows():
        combo = r["inputs"].split(" + ")
        params = fit_method(r["mode"], r["lam"], [inputs[n][0] for n in combo], y_sup)
        sc = apply_method(r["mode"], params, [inputs[n][1][val_rows] for n in combo])
        val_f1.append(macro_f1(y_val, sc.argmax(axis=1)))
    cand["val_macro_F1_info_only"] = val_f1
    cand = cand.sort_values("cv_macro_F1", ascending=False)
    cand.to_csv(PRED_DIR / f"fusion_cv_candidates{tag}.csv", index=False)

    # ---------- 4. selection (CV only), then one honest validation check ----------
    sel = cand.iloc[0]
    combo = sel["inputs"].split(" + ")
    params = fit_method(sel["mode"], sel["lam"], [inputs[n][0] for n in combo], y_sup)
    lp_all = log_softmax(apply_method(sel["mode"], params, [inputs[n][1] for n in combo]))
    pv = lp_all[val_rows].argmax(axis=1)

    print("\nTop 12 candidates by cross-validated macro-F1 (validation shown for information):")
    print(cand.head(12).round(3).to_string(index=False))
    print("\nBest candidate per kind of input set (CV), for comparison:")
    kind = cand["inputs"].str.replace(r"zs:\S+", "zs", regex=True).str.replace(r"emonet/\w+", "emonet", regex=True)
    print(cand.assign(kind=kind).groupby("kind", sort=False).head(1).round(3).to_string(index=False))
    print(f"\nSELECTED (by CV only): {sel['inputs']}  [{sel['mode']}, lam {sel['lam']}], probe = {best_cfg}")
    print(f"  cross-validated macro-F1 on support: {sel['cv_macro_F1']:.3f}")
    print(f"  VALIDATION macro-F1 (honest check):  {macro_f1(y_val, pv):.3f}")
    print("  validation confusion (rows = true, columns = predicted):")
    print(pd.crosstab(pd.Series([OUR_CLASSES[i] for i in y_val], name="true"),
                      pd.Series([OUR_CLASSES[i] for i in pv], name="pred"))
          .reindex(index=OUR_CLASSES, columns=OUR_CLASSES, fill_value=0).to_string())

    probs = np.exp(lp_all)
    backbones = sorted({n.split(":")[1].split("/")[0] for n in combo if n.startswith("zs:")})
    out = pd.DataFrame({"face_id": all_ids, "view": "face", "method": f"fusion[{sel['mode']}]:" + sel["inputs"],
                        "backbone": "+".join(backbones) or best_cfg[0], "K": "all", "seed": 0})
    for i, c in enumerate(OUR_CLASSES):
        out[f"p_{c}"] = probs[:, i]
    out["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
    out.to_csv(PRED_DIR / f"fusion_selected{tag}.csv", index=False)
    with open(PRED_DIR / f"fusion_selected{tag}.json", "w", encoding="utf-8") as fh:
        json.dump({"inputs": combo, "mode": sel["mode"], "lam": None if pd.isna(sel["lam"]) else float(sel["lam"]),
                   "probe": list(map(str, best_cfg)), "cv_macro_F1": float(sel["cv_macro_F1"]),
                   "val_macro_F1": macro_f1(y_val, pv),
                   "params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in params.items()}},
                  fh, indent=1)
    print("\nSaved fusion_cv_probe.csv, fusion_cv_candidates.csv, fusion_selected.csv/.json")


if __name__ == "__main__":
    main()
