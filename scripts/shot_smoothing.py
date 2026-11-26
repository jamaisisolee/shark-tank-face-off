"""Phase 4, step 5 (B2.12): smooth each face's prediction with the same founder's nearby faces.

Pre-registered in EXECUTION_PLAN.md (Step 7, "Phase 4", section 4.3).

Idea: a founder's expression rarely changes within a second or two, but single frames are noisy
(a mouth caught mid-word looks "surprised"). So replace each face's class probabilities by a
weighted average with the founder's other faces nearby in time:

    p_smooth(i) = (w_self * p(i) + sum of p(j) over neighbours j) / (w_self + number of neighbours)

Neighbours: faces (any crop, labelled or not) of the SAME founder, either in the same camera shot
(`shot_id`) or within |dt| <= 1, 2 or 4 seconds (`t_episode`). Frames are sampled once per second.
Options: window in {shot, 1 s, 2 s, 4 s} x w_self in {1, 2, 4}, plus "none" (no smoothing).

Models (probabilities for all 16,792 founder crops):
  zeroshot          zero-shot CLIP ViT-B/16, frozen prompts
  probe+zs+founder  linear probe + zero-shot, founder-normalised, K = all, lambda/w re-derived with
                    the GATE selection rule (best validation macro-F1)
  combined          the GATE's combined model, data/predictions/fusion_selected.csv

Selection (validation only): per model, the option with the best macro-F1. Pre-registered rule:
smoothing is ADOPTED only if that option beats no smoothing by more than 0.01 macro-F1.

    uv run python scripts/shot_smoothing.py                      # validation: grid + selection
    uv run python scripts/shot_smoothing.py --test --confirm     # ONCE, after the settings are frozen

Writes results/tables/phase4/smoothing_{validation,test}.{csv,md} and
data/predictions/phase4/smoothing_selected.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import macro_f1  # noqa: E402
from clip_features import load_features  # noqa: E402
from clip_zeroshot import OUR_CLASSES, text_features  # noqa: E402
from identity_norm import FOUNDER_FACES, normalise_features  # noqa: E402
from linear_probe import LAMS, WS, fit_logreg, log_softmax  # noqa: E402
from phase4_memory import BACKBONE, GRID_OUT, TABLE_OUT, VIEW  # noqa: E402
from predictions import ROOT, load_faces, to_md  # noqa: E402

FUSION = ROOT / "data" / "predictions" / "fusion_selected.csv"
SUPPORT = ROOT / "annotations" / "four_class" / "support_pool.csv"
WINDOWS = ["shot", 1, 2, 4]
W_SELF = [1, 2, 4]
ADOPT_MARGIN = 0.01
SELECTED = GRID_OUT / "smoothing_selected.json"
P_COLS = [f"p_{c}" for c in OUR_CLASSES]


# ---------------------------------------------------------------- model probabilities (all crops)
def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def model_probabilities(crops: pd.Series) -> tuple[dict[str, np.ndarray], dict]:
    """{model: (crops x 4) class probabilities, rows in the order of `crops`} and model notes."""
    feats, row_of = load_features(BACKBONE, VIEW)
    rows = row_of[crops].to_numpy()
    zs_logits = 100 * feats @ text_features(BACKBONE).T
    probs = {"zeroshot": softmax(zs_logits[rows])}

    # Probe + zero-shot + founder normalisation, K = all, exactly as linear_probe.py / the GATE.
    val, pool = load_faces("validation"), pd.read_csv(SUPPORT)
    held_out = set(pd.concat([load_faces(s) for s in ["validation", "test_random", "test_targeted"]])["face_id"])
    x = normalise_features(feats, row_of, "founder")
    fit = row_of[~row_of.index.isin(held_out)].to_numpy()
    x = (x - x[fit].mean(axis=0)) / (x[fit].std(axis=0) + 1e-6)
    xs, ys = x[row_of[pool["face_id"]].to_numpy()], pool["label"].map(OUR_CLASSES.index).to_numpy()
    zs_logp, vr = log_softmax(zs_logits), row_of[val["face_id"]].to_numpy()
    y_val = val["label"].map(OUR_CLASSES.index).to_numpy()
    best = None
    for lam in LAMS:
        wts, bias = fit_logreg(xs, ys, lam, balanced=True)
        lp = log_softmax(x @ wts + bias)
        for w in WS:
            combo = (1 - w) * lp + w * zs_logp
            f1 = macro_f1(y_val, combo[vr].argmax(axis=1))
            if best is None or f1 > best[0]:  # first grid point wins ties, as at the GATE
                best = (f1, lam, w, combo)
    probs["probe+zs+founder"] = softmax(best[3][rows])
    notes = {"probe+zs+founder": {"lam": best[1], "w_zeroshot": best[2], "validation_macro_F1": round(best[0], 4)}}

    fus = pd.read_csv(FUSION).set_index("face_id")
    probs["combined"] = fus.loc[crops, P_COLS].to_numpy()
    return probs, notes


# ---------------------------------------------------------------- smoothing
def neighbour_lists(faces: pd.DataFrame, crops: pd.DataFrame) -> dict:
    """{window: list (one per evaluated face) of crop positions of its neighbours, itself excluded}."""
    pos = pd.Series(np.arange(len(crops)), index=crops["face_id"])
    by_founder = {f: g for f, g in crops.groupby("founder_id")}
    out = {w: [] for w in WINDOWS}
    for r in faces.itertuples():
        g = by_founder[r.founder_id]
        g = g[g["face_id"] != r.face_id]
        for w in WINDOWS:
            near = g[g["shot_id"] == r.shot_id] if w == "shot" else g[(g["t_episode"] - r.t_episode).abs() <= w]
            out[w].append(pos[near["face_id"]].to_numpy())
    return out


def smooth(p_all: np.ndarray, own: np.ndarray, neighbours: list, w_self: float) -> np.ndarray:
    out = np.empty((len(own), p_all.shape[1]))
    for i, (o, nb) in enumerate(zip(own, neighbours)):
        out[i] = (w_self * p_all[o] + p_all[nb].sum(axis=0)) / (w_self + len(nb))
    return out


def score(faces: pd.DataFrame, pred: np.ndarray, base_pred: np.ndarray) -> dict:
    y = faces["label"].map(OUR_CLASSES.index).to_numpy()
    talk = faces["talking"].to_numpy() == 1
    return {"macro_F1": macro_f1(y, pred),
            "F1_talking": macro_f1(y[talk], pred[talk]), "F1_not_talking": macro_f1(y[~talk], pred[~talk]),
            "changed": np.mean(pred != base_pred),
            "fixed": np.mean((pred == y) & (base_pred != y)), "broken": np.mean((pred != y) & (base_pred == y))}


def run_split(split: str, probs: dict, crops: pd.DataFrame, options, collect: list | None = None) -> pd.DataFrame:
    faces = load_faces(split).merge(crops[["face_id", "shot_id", "t_episode"]], on="face_id")
    own = pd.Series(np.arange(len(crops)), index=crops["face_id"])[faces["face_id"]].to_numpy()
    nbs = neighbour_lists(faces, crops)
    rows = []
    for model, p_all in probs.items():
        base = p_all[own].argmax(axis=1)
        for window, w_self in options(model):
            p_s = p_all[own] if window == "none" else smooth(p_all, own, nbs[window], w_self)
            pred = p_s.argmax(axis=1)
            if collect is not None:  # predictions in the shared format, for evaluate.py
                d = pd.DataFrame({"face_id": faces["face_id"], "view": VIEW, "method": f"smoothing:{model}",
                                  "norm": "none" if window == "none" else f"{window}-w{w_self}",
                                  "backbone": "-", "K": "-", "seed": "-"})
                d[P_COLS] = p_s
                d["pred"] = [OUR_CLASSES[i] for i in pred]
                collect.append(d)
            share = np.nan if window == "none" else np.mean([len(n) > 0 for n in nbs[window]])
            rows.append({"split": split, "model": model, "window": str(window), "w_self": w_self,
                         "share_with_neighbours": share, **score(faces, pred, base)})
    return pd.DataFrame(rows)


def table_md(d: pd.DataFrame, title: str, note: str) -> str:
    t = d.assign(**{c: (100 * d[c]).round(1) for c in ["changed", "fixed", "broken", "share_with_neighbours"]},
                 **{c: d[c].round(3) for c in ["macro_F1", "F1_talking", "F1_not_talking"]})
    cols = ["model", "window", "w_self", "macro_F1", "F1_talking", "F1_not_talking", "share_with_neighbours",
            "changed", "fixed", "broken"]
    t = t[[c for c in ["split"] + cols if c in t]]
    t.columns = [{"share_with_neighbours": "% with ≥1 neighbour", "changed": "% changed",
                  "fixed": "% fixed", "broken": "% broken"}.get(c, c) for c in t.columns]
    return f"# {title}\n\n{note}\n\n{to_md(t)}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", action="store_true", help="score the frozen selected settings on test (ONCE)")
    ap.add_argument("--confirm", action="store_true", help="required with --test")
    args = ap.parse_args()

    crops = pd.read_parquet(FOUNDER_FACES, columns=["face_id", "founder_id", "shot_id", "t_episode"])
    probs, notes = model_probabilities(crops["face_id"])
    TABLE_OUT.mkdir(parents=True, exist_ok=True)

    if not args.test:
        grid = [("none", 0)] + [(w, s) for w in WINDOWS for s in W_SELF]
        res = run_split("validation", probs, crops, lambda m: grid)
        selected = {}
        for model, d in res.groupby("model", sort=False):
            none = d[d["window"] == "none"].iloc[0]
            best = d[d["window"] != "none"].loc[lambda x: x["macro_F1"].idxmax()]
            adopt = bool(best["macro_F1"] > none["macro_F1"] + ADOPT_MARGIN)
            selected[model] = {"window": best["window"], "w_self": int(best["w_self"]),
                               "validation_macro_F1_none": round(float(none["macro_F1"]), 4),
                               "validation_macro_F1_best": round(float(best["macro_F1"]), 4),
                               "adopted": adopt, **notes.get(model, {})}
        res.to_csv(TABLE_OUT / "smoothing_validation.csv", index=False)
        SELECTED.parent.mkdir(parents=True, exist_ok=True)
        SELECTED.write_text(json.dumps(selected, indent=2) + "\n")
        sel = pd.DataFrame([{"model": m, **v} for m, v in selected.items()])
        md = table_md(res, "Phase 4.3: smoothing over a founder's nearby faces, validation (post-GATE)",
                      "Selected on these 500 faces (optimistic). Adopted only if the best option beats "
                      f"'none' by > {ADOPT_MARGIN} macro-F1 (pre-registered).\n\n## Selection\n\n" + to_md(sel)
                      + "\n\n## Full grid")
        (TABLE_OUT / "smoothing_validation.md").write_text(md)
        print(to_md(sel))
        print(f"\nwrote {TABLE_OUT.relative_to(ROOT)}/smoothing_validation.{{csv,md}} and "
              f"{SELECTED.relative_to(ROOT)}")
        return

    if not args.confirm:
        raise SystemExit("--test scores the test sets: run it once, after the settings are frozen "
                         "in EXECUTION_PLAN.md, with --confirm")
    selected = json.loads(SELECTED.read_text())
    def as_window(w: str):  # the JSON stores windows as text ("shot", "1", "2", "4")
        return w if w == "shot" else int(w)

    opts = lambda m: [("none", 0), (as_window(selected[m]["window"]), selected[m]["w_self"])]  # noqa: E731
    collect = []
    res = pd.concat([run_split(s, probs, crops, opts, collect) for s in ["test_random", "test_targeted"]])
    res.to_csv(TABLE_OUT / "smoothing_test.csv", index=False)
    # Founder-bootstrap CIs and paired Δ vs no smoothing, with the shared scorer (evaluate.py).
    from evaluate import evaluate_split
    from predictions import load_predictions
    pred_dir = GRID_OUT / "test"
    pred_dir.mkdir(parents=True, exist_ok=True)
    allp = pd.concat(collect).drop_duplicates(["face_id", "method", "norm"])
    ci_rows = []
    for model in probs:
        path = pred_dir / f"smoothing_{model.replace('+', '_')}.csv"
        allp[allp["method"] == f"smoothing:{model}"].to_csv(path, index=False)
        for split in ["test_random", "test_targeted"]:
            out = ROOT / "data" / "results" / "eval" / "phase4" / f"smoothing_{model}" / split
            out.mkdir(parents=True, exist_ok=True)
            evaluate_split(load_predictions([path]), split, f"smoothing:{model} face", 2000, out)
            ci_rows.append(pd.read_csv(out / "metrics.csv").assign(split=split, model=model))
    ci = pd.concat(ci_rows)
    ci.to_csv(TABLE_OUT / "smoothing_test_ci.csv", index=False)
    show = ci.assign(F1=ci.apply(lambda r: f"{r.macro_F1:.3f} [{r.macro_F1_ci_low:.3f}, {r.macro_F1_ci_high:.3f}]", axis=1),
                     delta=ci.apply(lambda r: "—" if "-w" not in r.run else
                                    f"{100 * r.diff_vs_ref:+.1f} [{100 * r.diff_ci_low:+.1f}, {100 * r.diff_ci_high:+.1f}]",
                                    axis=1))[["split", "run", "F1", "delta"]]
    show.columns = ["split", "run", "macro-F1 [95% CI]", "Δ vs no smoothing [95% CI]"]
    print(to_md(show))
    (TABLE_OUT / "smoothing_test.md").write_text(table_md(
        res, "Phase 4.3: smoothing, test (post-GATE, run once)",
        "Settings frozen from validation (data/predictions/phase4/smoothing_selected.json). Founder-bootstrap "
        "CIs and paired Δ from evaluate.py:\n\n" + to_md(show)))
    print(to_md(res.round(3)))


if __name__ == "__main__":
    main()
