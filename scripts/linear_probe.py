"""Linear probe: a simple classifier trained on the CLIP features of labelled support faces
(NEXT_STEPS.md Phase 1.3; TOP_MARKS_PLAN section 3B).

Question it answers: does Tip-Adapter's cache beat simply TRAINING a classifier on the same
labelled examples?

  - Logistic regression (one weight per feature and class), written in PyTorch so the project
    needs no extra package. L2 penalty `lam` stops it from memorising the few examples.
  - Trained on exactly the same support faces as Tip-Adapter: K = 1, 4, 8, 16, 32 per class
    (at most 2 per founder per class, 10 draws), and K = "all" (all 748 support faces, with
    class weights so the 438 neutral faces don't drown out the 69 surprised ones).
  - Optional identity normalisation (--norm founder|random|global, see identity_norm.py).
  - Also scored COMBINED with zero-shot CLIP: average of the two models' log-probabilities,
    weight w on zero-shot (w = 0: probe alone).
  - lam and w are chosen on VALIDATION; the test set is never touched here.

Features are standardised (mean 0, sd 1 per number) using faces that are neither validation
nor test (support + unlabelled faces), so no validation/test information is used.

Usage (from the repository root):
    uv run scripts/linear_probe.py                          # face view, raw features
    uv run scripts/linear_probe.py --view wide --norm founder
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_features import MODELS, ROOT, VIEWS, load_features  # noqa: E402
from clip_tip_adapter import K_VALUES, SEEDS, SUPPORT, draw_support  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, scores, text_features  # noqa: E402
from identity_norm import NORM_MODES, normalise_features  # noqa: E402

TEST_FILES = [
    ROOT / "annotations" / "four_class" / "test_round1_random.csv",
    ROOT / "annotations" / "four_class" / "test_targeted.csv",
]
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # L2 penalty strengths searched on validation
WS = [0.0, 0.25, 0.5, 0.75, 0.9]  # weight on zero-shot when combining (0 = probe alone); 0.9 added in Phase 2 (0.75 was often best = grid edge)


def fit_logreg(x: np.ndarray, y: np.ndarray, lam: float, balanced: bool) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression with an L2 penalty, fitted with L-BFGS. Returns W, b."""
    xt = torch.from_numpy(x).double()
    yt = torch.from_numpy(np.array(y, dtype=np.int64))
    n_cls = len(OUR_CLASSES)
    counts = np.bincount(y, minlength=n_cls).astype(float)
    weight = len(y) / (n_cls * np.where(counts > 0, counts, 1)) if balanced else np.ones(n_cls)
    w = torch.zeros(x.shape[1], n_cls, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(n_cls, dtype=torch.float64, requires_grad=True)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weight))
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = loss_fn(xt @ w + b, yt) + lam * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), b.detach().numpy()


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=VIEWS, default="face")
    parser.add_argument("--norm", choices=NORM_MODES, default="none")
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    args = parser.parse_args()

    val = pd.read_csv(VALIDATION)
    pool = pd.read_csv(SUPPORT)
    test_ids = set(pd.concat([pd.read_csv(f) for f in TEST_FILES])["face_id"])
    true = val["label"].reset_index(drop=True)
    y_index = {c: i for i, c in enumerate(OUR_CLASSES)}

    rows, pred_frames = [], []
    for name in args.models:
        feats, row_of = load_features(name, args.view)
        zs_logp = log_softmax(100 * feats[row_of[val["face_id"]].to_numpy()] @ text_features(name).T)
        x_all = normalise_features(feats, row_of, args.norm)
        # Standardise with faces that are neither validation nor test.
        fit_rows = row_of[~row_of.index.isin(set(val["face_id"]) | test_ids)].to_numpy()
        mu, sd = x_all[fit_rows].mean(axis=0), x_all[fit_rows].std(axis=0) + 1e-6
        x_all = (x_all - mu) / sd
        xv = x_all[row_of[val["face_id"]].to_numpy()]
        print(f"{name}, {args.view} view, norm={args.norm}: training probes...", flush=True)

        for k in K_VALUES:
            seeds = [0] if k == "all" else SEEDS
            f1 = {(lam, w): [] for lam in LAMS for w in WS}
            store = {}  # (lam, w, seed) -> log-probabilities on validation, for the predictions file
            for seed in seeds:
                sup = draw_support(pool, k, seed)
                xs = x_all[row_of[sup["face_id"]].to_numpy()]
                ys = sup["label"].map(y_index).to_numpy()
                for lam in LAMS:
                    wts, bias = fit_logreg(xs, ys, lam, balanced=(k == "all"))
                    probe_logp = log_softmax(xv @ wts + bias)
                    for w in WS:
                        combo = (1 - w) * probe_logp + w * zs_logp
                        store[(lam, w, seed)] = combo
                        pred = pd.Series([OUR_CLASSES[i] for i in combo.argmax(axis=1)])
                        f1[(lam, w)].append(scores(true, pred)["macro_F1"])
            # Validation predictions at the settings chosen on validation (mean over draws):
            # probe alone (w = 0) and probe + zero-shot (best w), in the shared format.
            alone_best = max((key for key in f1 if key[1] == 0), key=lambda key: np.mean(f1[key]))
            combo_best = max(f1, key=lambda key: np.mean(f1[key]))
            for method, (lam_b, w_b) in [("linear_probe", alone_best), ("linear_probe+zeroshot", combo_best)]:
                for seed in seeds:
                    lp_v = store[(lam_b, w_b, seed)]
                    probs = np.exp(lp_v - lp_v.max(axis=1, keepdims=True))
                    probs /= probs.sum(axis=1, keepdims=True)
                    df = pd.DataFrame({"face_id": val["face_id"], "view": args.view, "method": method,
                                       "norm": args.norm, "backbone": name, "K": str(k), "seed": seed,
                                       "lam": lam_b, "w_zeroshot": w_b})
                    for i, c in enumerate(OUR_CLASSES):
                        df[f"p_{c}"] = probs[:, i]
                    df["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
                    pred_frames.append(df)
            for (lam, w), vals in f1.items():
                rows.append(
                    {
                        "model": name,
                        "view": args.view,
                        "norm": args.norm,
                        "K": str(k),
                        "lam": lam,
                        "w_zeroshot": w,
                        "n_draws": len(seeds),
                        "macro_F1_mean": np.mean(vals),
                        "macro_F1_sd": np.std(vals),
                    }
                )
            print(f"  K={k} done", flush=True)

    res = pd.DataFrame(rows)
    suffix = "" if args.norm == "none" else f"_norm-{args.norm}"
    out = ROOT / "data" / "predictions" / f"linear_probe_validation_grid_{args.view}{suffix}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    pred_out = ROOT / "data" / "predictions" / "phase2" / f"preds_linear_probe_{args.view}_{args.norm}.csv"
    pred_out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(pred_frames).to_csv(pred_out, index=False)

    show = ["model", "K", "lam", "w_zeroshot", "macro_F1_mean", "macro_F1_sd"]
    alone = res[res["w_zeroshot"] == 0]
    print(f"\nProbe ALONE, best lam per K ({args.view} view, norm={args.norm}):")
    print(alone.loc[alone.groupby(["model", "K"], sort=False)["macro_F1_mean"].idxmax()][show].round(3).to_string(index=False))
    print("\nProbe + zero-shot, best lam and w per K:")
    print(res.loc[res.groupby(["model", "K"], sort=False)["macro_F1_mean"].idxmax()][show].round(3).to_string(index=False))
    print(f"\nFull grid saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
