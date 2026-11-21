"""Phase 3: test predictions for Tip-Adapter and the linear probe at the FROZEN (GATE) settings.

Nothing is chosen here. Every setting is read from the Phase 2 files:
  - Tip-Adapter alpha/beta per backbone x view x norm x K: data/predictions/phase2/tip_selected.csv
  - Linear probe lam and zero-shot weight w per backbone x view x norm x K (probe alone and
    probe + zero-shot): the `lam` / `w_zeroshot` columns of
    data/predictions/phase2/preds_linear_probe_{view}_{norm}.csv
Support draws, seeds, feature standardisation and identity normalisation are the same code as in
Phase 2 (draw_support, normalise_features, ...), so the models are exactly the ones validated.

Safety check: for every run the script first rebuilds the VALIDATION predictions and compares
them with the saved Phase 2 files. If they do not match, it stops before writing test predictions.

Test faces are only PREDICTED here, never scored: Alissa runs evaluate.py once on the outputs.

Outputs (shared format + norm column, both test sets in one file; one part file per run so an
interrupted job resumes where it stopped):
    data/predictions/phase3/parts/*.csv
    data/predictions/phase3/preds_tip_adapter_test.csv
    data/predictions/phase3/preds_linear_probe_test.csv

Usage (from the repository root):
    uv run scripts/phase3_test_predictions.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
from clip_features import MODELS, ROOT, VIEWS, load_features  # noqa: E402
from clip_tip_adapter import K_VALUES, SEEDS, SUPPORT, cache_values, draw_support  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, text_features  # noqa: E402
from identity_norm import NORM_MODES, normalise_features  # noqa: E402
from linear_probe import TEST_FILES, fit_logreg, log_softmax  # noqa: E402

P2 = ROOT / "data" / "predictions" / "phase2"
OUT = ROOT / "data" / "predictions" / "phase3"
PARTS = OUT / "parts"
# Rebuilt vs saved validation predictions. The probe's L-BFGS fit can differ by ~1e-3 in a
# probability between machines (rounding), with identical labels, so the check allows that.
TOL = 0.02  # max allowed difference in a probability
MIN_AGREE = 0.995  # min share of identical predicted labels


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def frame(face_ids, probs, view, method, norm, backbone, k, seed, extra=None) -> pd.DataFrame:
    df = pd.DataFrame({"face_id": list(face_ids), "view": view, "method": method, "norm": norm,
                       "backbone": backbone, "K": str(k), "seed": seed, **(extra or {})})
    for i, c in enumerate(OUR_CLASSES):
        df[f"p_{c}"] = probs[:, i]
    df["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
    return df


def check(rebuilt: pd.DataFrame, saved: pd.DataFrame, what: str) -> None:
    """Rebuilt validation predictions must equal the saved Phase 2 ones."""
    keys = ["face_id", "K", "seed"]
    s = saved.copy()
    s["K"], s["seed"] = s["K"].astype(str), s["seed"].astype(int)
    m = rebuilt.merge(s, on=keys, suffixes=("", "_saved"), validate="one_to_one")
    if len(m) != len(rebuilt) or len(m) != len(s):
        raise SystemExit(f"{what}: rebuilt {len(rebuilt)} rows, saved {len(s)}, matched {len(m)}")
    diff = max(np.abs(m[f"p_{c}"] - m[f"p_{c}_saved"]).max() for c in OUR_CLASSES)
    agree = (m["pred"] == m["pred_saved"]).mean()
    if diff > TOL or agree < MIN_AGREE:
        raise SystemExit(f"{what}: validation predictions differ from Phase 2 (max prob diff {diff:.2e}, "
                         f"pred agreement {agree:.4f}). Stopping before writing test predictions.")
    print(f"  check OK ({what}): max prob diff {diff:.1e}, pred agreement {agree:.4f}", flush=True)


def main() -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    val, pool = pd.read_csv(VALIDATION), pd.read_csv(SUPPORT)
    test = pd.concat([pd.read_csv(f) for f in TEST_FILES], ignore_index=True)
    assert test["face_id"].is_unique and not set(test["face_id"]) & set(val["face_id"])
    assert not set(test["founder_id"]) & set(pool["founder_id"]), "test founder in support pool"
    print(f"{len(test)} test faces ({len(TEST_FILES)} files), {len(val)} validation faces", flush=True)

    tip_sel = pd.read_csv(P2 / "tip_selected.csv", dtype={"K": str})
    tip_saved = pd.read_csv(P2 / "preds_tip_adapter.csv", dtype={"K": str})
    y_index = {c: i for i, c in enumerate(OUR_CLASSES)}

    for backbone in MODELS:
        txt = text_features(backbone)
        for view in VIEWS:
            feats, row_of = load_features(backbone, view)
            missing = set(test["face_id"]) - set(row_of.index)
            if missing:
                raise SystemExit(f"{backbone} {view}: {len(missing)} test faces have no features")
            rv, rt = row_of[val["face_id"]].to_numpy(), row_of[test["face_id"]].to_numpy()
            zs_v, zs_t = 100 * feats[rv] @ txt.T, 100 * feats[rt] @ txt.T
            for norm in NORM_MODES:
                tag = f"{backbone}_{view}_{norm}"
                fc = normalise_features(feats, row_of, norm)

                # ---------------- Tip-Adapter ----------------
                part = PARTS / f"tip_adapter_{tag}.csv"
                if part.exists():
                    print(f"{tag} tip_adapter: already done, skipping", flush=True)
                else:
                    v_frames, t_frames = [], []
                    for k in K_VALUES:
                        sel = tip_sel[(tip_sel.backbone == backbone) & (tip_sel.view == view)
                                      & (tip_sel.norm == norm) & (tip_sel.K == str(k))]
                        assert len(sel) == 1, (tag, k)
                        alpha, beta = float(sel.alpha.iloc[0]), float(sel.beta.iloc[0])
                        for seed in ([0] if k == "all" else SEEDS):
                            sup = draw_support(pool, k, seed)
                            keys, vals = fc[row_of[sup["face_id"]].to_numpy()], cache_values(sup["label"])
                            for q_rows, zs, faces, out in [(rv, zs_v, val, v_frames), (rt, zs_t, test, t_frames)]:
                                logits = zs + alpha * (np.exp(-beta * (1 - fc[q_rows] @ keys.T)) @ vals)
                                out.append(frame(faces["face_id"], softmax(logits), view, "tip_adapter", norm,
                                                 backbone, k, seed, {"alpha": alpha, "beta": beta}))
                    saved = tip_saved[(tip_saved.backbone == backbone) & (tip_saved.view == view)
                                      & (tip_saved.norm == norm)]
                    check(pd.concat(v_frames), saved, f"{tag} tip_adapter")
                    pd.concat(t_frames).to_csv(part, index=False)
                    print(f"{tag} tip_adapter: test predictions saved", flush=True)

                # ---------------- Linear probe (alone and + zero-shot) ----------------
                part = PARTS / f"linear_probe_{tag}.csv"
                if part.exists():
                    print(f"{tag} linear_probe: already done, skipping", flush=True)
                    continue
                saved = pd.read_csv(P2 / f"preds_linear_probe_{view}_{norm}.csv", dtype={"K": str})
                saved = saved[saved.backbone == backbone]
                settings = saved.groupby(["method", "K"])[["lam", "w_zeroshot"]].agg(["min", "max"])
                assert (settings.xs("min", axis=1, level=1) == settings.xs("max", axis=1, level=1)).all().all()
                settings = settings.xs("min", axis=1, level=1)
                # Same standardisation as linear_probe.py: faces that are neither validation nor test.
                x_all = normalise_features(feats, row_of, norm)
                fit_rows = row_of[~row_of.index.isin(set(val["face_id"]) | set(test["face_id"]))].to_numpy()
                mu, sd = x_all[fit_rows].mean(axis=0), x_all[fit_rows].std(axis=0) + 1e-6
                x_all = (x_all - mu) / sd
                lzs_v, lzs_t = log_softmax(zs_v), log_softmax(zs_t)
                v_frames, t_frames = [], []
                for k in K_VALUES:
                    for seed in ([0] if k == "all" else SEEDS):
                        sup = draw_support(pool, k, seed)
                        xs = x_all[row_of[sup["face_id"]].to_numpy()]
                        ys = sup["label"].map(y_index).to_numpy()
                        fitted = {}
                        for method in ["linear_probe", "linear_probe+zeroshot"]:
                            lam, w = settings.loc[(method, str(k))]
                            if lam not in fitted:
                                fitted[lam] = fit_logreg(xs, ys, lam, balanced=(k == "all"))
                            wts, bias = fitted[lam]
                            for q_rows, lzs, faces, out in [(rv, lzs_v, val, v_frames), (rt, lzs_t, test, t_frames)]:
                                combo = (1 - w) * log_softmax(x_all[q_rows] @ wts + bias) + w * lzs
                                out.append(frame(faces["face_id"], softmax(combo), view, method, norm, backbone,
                                                 k, seed, {"lam": lam, "w_zeroshot": w}))
                rebuilt = pd.concat(v_frames)
                for method in ["linear_probe", "linear_probe+zeroshot"]:
                    check(rebuilt[rebuilt.method == method], saved[saved.method == method], f"{tag} {method}")
                pd.concat(t_frames).to_csv(part, index=False)
                print(f"{tag} linear_probe: test predictions saved", flush=True)

    for method in ["tip_adapter", "linear_probe"]:
        files = sorted(PARTS.glob(f"{method}_*.csv"))
        out = OUT / f"preds_{method}_test.csv"
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d.to_csv(out, index=False)
        print(f"{out.relative_to(ROOT)}: {len(files)} runs, {len(d)} rows", flush=True)


if __name__ == "__main__":
    main()
