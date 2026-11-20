"""Refit the FROZEN combined model on support + validation faces (post-GATE option, 20 Nov).

Same pipeline and settings as chosen at the GATE (fusion_selected.json: inputs, combination mode,
stacker lambda, probe backbone / features / normalisation / mirror / lambda). Nothing is
re-selected. The only change: the probe and the stacker are fitted on the 748 support + 500
validation faces (1,248 faces, 63 founders) instead of the 748 support faces only.

Why: more labelled faces and more founders for the model that scores faces for RQ2.
Cost: validation can no longer check it (it is training data now), so its only honest score is
the test set, run once with the other methods. The founder-grouped CV on the 1,248 faces is
printed for information.

As in fusion.py: the stacker is fitted on OUT-OF-FOLD probe predictions (founder-grouped CV),
so it never sees a probe prediction for a face the probe was trained on.

Outputs (data/predictions/):
    fusion_selected{tag}.csv   predictions for ALL crops (shared format; test not scored here)
    fusion_selected{tag}.json  settings + fitted parameters

Usage (from the repository root):
    uv run scripts/fusion_refit.py                                   # GATE model, tag _refit
    uv run scripts/fusion_refit.py --selected fusion_selected_vitl.json --tag _vitl_refit
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from calibrate import macro_f1  # noqa: E402
from clip_features import load_features  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, text_features  # noqa: E402
from emonet_map import map_to_four  # noqa: E402
from fusion import LOGP_FLOOR, PRED_DIR, SUPPORT, apply_method, cv_logp, cv_method, fit_method  # noqa: E402
from identity_norm import normalise_features  # noqa: E402
from linear_probe import TEST_FILES, fit_logreg, log_softmax  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected", default="fusion_selected.json")
    parser.add_argument("--tag", default="_refit")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))

    sel = json.loads((PRED_DIR / args.selected).read_text(encoding="utf-8"))
    p_bb, p_feats, p_norm, p_tta, p_lam = sel["probe"]
    p_lam = float(p_lam)
    print(f"Frozen pipeline: {sel['inputs']} [{sel['mode']}, lam {sel['lam']}], probe {sel['probe']}")

    idx = {c: i for i, c in enumerate(OUR_CLASSES)}
    sup, val = pd.read_csv(SUPPORT), pd.read_csv(VALIDATION)
    train = pd.concat([sup, val], ignore_index=True)
    assert train["face_id"].is_unique
    test_ids = set(pd.concat([pd.read_csv(f) for f in TEST_FILES])["face_id"])
    assert not test_ids & set(train["face_id"])
    y = train["label"].map(idx).to_numpy()
    founders = train["founder_id"].astype(str).to_numpy()
    print(f"Training faces: {len(train)} ({len(sup)} support + {len(val)} validation), "
          f"{len(np.unique(founders))} founders")

    _, row_of = load_features("RN50", "face")
    all_ids = row_of.index.to_numpy()
    rows = row_of[train["face_id"]].to_numpy()
    # Same standardisation as fusion.py (no labels; neither validation nor test faces).
    fit_rows = row_of[~row_of.index.isin(set(val["face_id"]) | test_ids)].to_numpy()

    # ---- probe features
    xs = []
    for view in p_feats.split("+"):
        feats, r = load_features(p_bb, view, p_tta)
        assert (r.index == row_of.index).all()
        xn = normalise_features(feats, r, p_norm)
        mu, sd = xn[fit_rows].mean(axis=0), xn[fit_rows].std(axis=0) + 1e-6
        xs.append(((xn - mu) / sd).astype(np.float32))
    x = np.hstack(xs)

    # ---- inputs: out-of-fold on the training faces, full predictions for every crop
    inputs = {}
    for name in sel["inputs"]:
        if name == "probe":
            oof, f1 = cv_logp(x[rows], y, founders, p_lam)
            w, b = fit_logreg(x[rows], y, p_lam, balanced=True)
            inputs[name] = (oof, log_softmax(x @ w + b))
            print(f"  probe: founder-grouped CV macro-F1 on {len(train)} faces = {f1:.3f}")
        elif name.startswith("zs:"):
            bb, view, tta = name[3:].split("/")
            feats, r = load_features(bb, view, tta)
            assert (r.index == row_of.index).all()
            z = np.maximum(log_softmax(100 * feats @ text_features(bb).T), LOGP_FLOOR)
            inputs[name] = (z[rows], z)
        elif name.startswith("emonet/"):
            f = {"none": "emonet_8.csv", "flip": "emonet_8_flip.csv"}[name.split("/")[1]]
            p4 = map_to_four(pd.read_csv(PRED_DIR / f)).set_index("face_id").reindex(all_ids)
            e = np.maximum(np.log(p4[[f"p_{c}" for c in OUR_CLASSES]].to_numpy() + 1e-12), LOGP_FLOOR)
            inputs[name] = (e[rows], e)
        else:
            raise SystemExit(f"unknown input {name}")

    parts_train = [inputs[n][0] for n in sel["inputs"]]
    cv = cv_method(sel["mode"], sel["lam"], parts_train, y, founders)
    print(f"  whole pipeline: founder-grouped CV macro-F1 on {len(train)} faces = {cv:.3f} "
          f"(GATE model: {sel['cv_macro_F1']:.3f} on support only; not directly comparable)")

    params = fit_method(sel["mode"], sel["lam"], parts_train, y)
    lp_all = log_softmax(apply_method(sel["mode"], params, [inputs[n][1] for n in sel["inputs"]]))
    probs = np.exp(lp_all)
    agree = (probs.argmax(axis=1) == pd.read_csv(PRED_DIR / args.selected.replace(".json", ".csv"))
             .set_index("face_id").reindex(all_ids)["pred"].map(idx).to_numpy()).mean()
    print(f"  same predicted class as the frozen model on {agree:.1%} of all crops")

    out = pd.DataFrame({"face_id": all_ids, "view": "face",
                        "method": f"fusion_refit[{sel['mode']}]:" + " + ".join(sel["inputs"]),
                        "backbone": p_bb, "K": "all", "seed": 0})
    for i, c in enumerate(OUR_CLASSES):
        out[f"p_{c}"] = probs[:, i]
    out["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
    out.to_csv(PRED_DIR / f"fusion_selected{args.tag}.csv", index=False)
    with open(PRED_DIR / f"fusion_selected{args.tag}.json", "w", encoding="utf-8") as fh:
        json.dump({**{k: sel[k] for k in ["inputs", "mode", "lam", "probe"]}, "refit_on": "support+validation",
                   "n_train": len(train), "cv_macro_F1_train": cv, "train_macro_F1_in_sample":
                   macro_f1(y, probs[rows].argmax(axis=1)),
                   "params": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in params.items()}},
                  fh, indent=1)
    print(f"Saved fusion_selected{args.tag}.csv/.json")


if __name__ == "__main__":
    main()
