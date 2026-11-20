"""RQ2 (exploratory): do expression features add to a smile-only funding baseline?

Follows the pre-registered plan in EXECUTION_PLAN.md ("RQ2 analysis plan"). Do not change
a setting here without recording it there as a deviation.

  faces    founder faces, good quality, window presentation+qa (or presentation only),
           labelled support faces left out, never post_decision
  scores   one probability per class per face from the frozen model (agreed prediction
           format; several seeds are averaged per face)
  aggregate face → shot (mean) → founder (mean over shots, ≥ 10 shots) → pitch (mean over founders)
  models   M0 business: log ask, equity offered, team size, any female founder
           M1 = M0 + P(happy);  M2 = M1 + P(surprised) + P(negative)
           L2 logistic regression, C = 1, standardised within training folds
  CV       leave one season out (seasons 8 + 9 merged) → 5 folds, out-of-fold predictions pooled
  metrics  ROC-AUC, PR-AUC, Brier; 95% CIs from 2,000 bootstrap samples of pitches;
           paired ΔAUC (M1 − M0, M2 − M1)

    uv run python scripts/rq2.py --placeholder                 # test: random scores, SHUFFLED outcomes
    uv run python scripts/rq2.py --scores <frozen model's predictions on all founder faces>
    uv run python scripts/rq2.py --scores <file> --window presentation   # robustness

--placeholder always shuffles the outcomes, so a test run can never reveal a funding result.
Writes data/results/rq2/<tag>.csv (metrics), <tag>_pitches.csv (features per pitch), <tag>.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from predictions import CLASSES, ROOT, load_predictions, to_md

FOUNDER_FACES = ROOT / "data" / "faces" / "founder_faces.parquet"
PITCHES = ROOT / "annotations" / "pitches.csv"
METADATA = ROOT / "data" / "external" / "shark_tank_us.csv"
SUPPORT = ROOT / "annotations" / "four_class" / "support_pool.csv"
OUT = ROOT / "data" / "results" / "rq2"

WINDOWS = {"primary": ["presentation", "qa"], "presentation": ["presentation"]}
MIN_SHOTS = 10
C_REG = 1.0
N_BOOT = 2000
SEASON_FOLD = {4: "S4", 5: "S5", 6: "S6", 7: "S7", 8: "S8+9", 9: "S8+9"}

M0 = ["log_ask", "equity_offered", "team_size", "any_female"]
MODELS = {"M0 business": M0,
          "M1 + smile": M0 + ["p_happy"],
          "M2 + expressions": M0 + ["p_happy", "p_surprised", "p_negative"]}
OUTCOMES = {"got_deal": "Got deal", "any_offer": "≥ 1 offer"}


# ---------------------------------------------------------------- data
def face_table(window: str) -> pd.DataFrame:
    ff = pd.read_parquet(FOUNDER_FACES)
    ff = ff[ff["good_quality"] & ff["window"].isin(WINDOWS[window])]
    assert not ff["window"].eq("post_decision").any()
    support = set(pd.read_csv(SUPPORT)["face_id"])
    return ff[~ff["face_id"].isin(support)][["face_id", "founder_id", "dataset_pitch_number", "shot_id"]]


def placeholder_scores(faces: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(len(CLASSES)), len(faces))
    return pd.DataFrame({"face_id": faces["face_id"].to_numpy(),
                         **{f"p_{c}": p[:, i] for i, c in enumerate(CLASSES)}})


def real_scores(paths) -> pd.DataFrame:
    d = load_predictions(paths)
    runs = d[["method", "backbone", "view", "K"]].drop_duplicates()
    if len(runs) != 1:
        raise SystemExit(f"--scores must hold ONE model run (the frozen model); found:\n{runs}")
    return d.groupby("face_id")[[f"p_{c}" for c in CLASSES]].mean().reset_index()  # average seeds


def aggregate(faces: pd.DataFrame, scores: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    p_cols = [f"p_{c}" for c in CLASSES]
    d = faces.merge(scores, on="face_id", how="left")
    n_missing = int(d[p_cols[0]].isna().sum())
    if n_missing:
        print(f"warning: {n_missing} of {len(d)} faces have no score and are left out")
        d = d.dropna(subset=p_cols)
    shot = d.groupby(["dataset_pitch_number", "founder_id", "shot_id"])[p_cols].mean().reset_index()
    founder = shot.groupby(["dataset_pitch_number", "founder_id"]).agg(
        n_shots=("shot_id", "size"), **{c: (c, "mean") for c in p_cols}).reset_index()
    kept = founder[founder["n_shots"] >= MIN_SHOTS]
    pitch = kept.groupby("dataset_pitch_number").agg(
        n_founders_scored=("founder_id", "size"), median_shots=("n_shots", "median"),
        **{c: (c, "mean") for c in p_cols}).reset_index()
    info = {"faces": len(d), "shots": len(shot), "founders": len(founder),
            "founders_kept": len(kept), "pitches": len(pitch)}
    return pitch, info


def pitch_table(expr: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_csv(PITCHES)
    m = pd.read_csv(METADATA)
    d = p.merge(m, left_on="dataset_pitch_number", right_on="Pitch Number", how="left", validate="one_to_one")
    assert d["Season Number"].notna().all(), "pitch without metadata"
    out = pd.DataFrame({
        "dataset_pitch_number": d["dataset_pitch_number"],
        "season": d["Season Number"].astype(int),
        "log_ask": np.log(d["Original Ask Amount"].astype(float)),
        "equity_offered": d["Original Offered Equity"].astype(float),
        "team_size": d["n_founders"].astype(float),
        "any_female": d["Pitchers Gender"].isin(["Female", "Mixed Team"]).astype(float),
        "got_deal": d["Got Deal"].astype(int),
        "any_offer": d["onscreen_outcome"].isin(["deal", "offer_declined"]).astype(int),
    })
    return out.merge(expr, on="dataset_pitch_number", how="inner")


# ---------------------------------------------------------------- model and metrics
def fit_logreg(x, y, c=C_REG):
    """L2 logistic regression, same objective as scikit-learn's default:
    0.5 * |w|^2 + C * sum(log-loss); intercept not penalised."""
    xb = np.column_stack([x, np.ones(len(x))])

    def f(wb):
        z = xb @ wb
        loss = np.sum(np.logaddexp(0, z) - y * z)
        grad = xb.T @ (1 / (1 + np.exp(-z)) - y)
        w = wb.copy(); w[-1] = 0
        return 0.5 * w @ w + c * loss, w + c * grad

    return minimize(f, np.zeros(xb.shape[1]), jac=True, method="L-BFGS-B").x


def predict(wb, x):
    return 1 / (1 + np.exp(-(np.column_stack([x, np.ones(len(x))]) @ wb)))


def oof_predictions(d: pd.DataFrame, cols: list, outcome: str) -> np.ndarray:
    folds = d["season"].map(SEASON_FOLD)
    p = np.zeros(len(d))
    for f in folds.unique():
        tr, te = (folds != f).to_numpy(), (folds == f).to_numpy()
        x_tr, x_te = d.loc[tr, cols].to_numpy(float), d.loc[te, cols].to_numpy(float)
        mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-9
        wb = fit_logreg((x_tr - mu) / sd, d.loc[tr, outcome].to_numpy(float))
        p[te] = predict(wb, (x_te - mu) / sd)
    return p


def auc(y, p):
    """ROC-AUC via the rank (Mann–Whitney) formula; ties count half."""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return (np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg))


def avg_precision(y, p):
    order = np.argsort(-p, kind="stable")
    y = y[order]
    if y.sum() == 0:
        return np.nan
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float(np.sum(prec * y) / y.sum())


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ci(x):
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores", nargs="+", type=Path, help="frozen model's predictions on all founder faces")
    src.add_argument("--placeholder", action="store_true", help="random scores and shuffled outcomes (test)")
    ap.add_argument("--window", default="primary", choices=list(WINDOWS))
    ap.add_argument("--tag", default=None, help="name for the output files")
    args = ap.parse_args()

    faces = face_table(args.window)
    scores = placeholder_scores(faces) if args.placeholder else real_scores(args.scores)
    expr, info = aggregate(faces, scores)
    d = pitch_table(expr)
    if args.placeholder:
        rng = np.random.default_rng(1)
        perm = rng.permutation(len(d))
        d[list(OUTCOMES)] = d[list(OUTCOMES)].to_numpy()[perm]  # never a real funding result
    tag = args.tag or ("PLACEHOLDER" if args.placeholder else "frozen") + f"_{args.window}"

    rng = np.random.default_rng(0)
    boot_idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    rows = []
    for outcome, oname in OUTCOMES.items():
        y = d[outcome].to_numpy()
        preds = {m: oof_predictions(d, cols, outcome) for m, cols in MODELS.items()}
        boot_auc = {m: np.array([auc(y[i], p[i]) for i in boot_idx]) for m, p in preds.items()}
        prev_model = None
        for m, p in preds.items():
            r = {"outcome": oname, "model": m, "n_pitches": len(d), "prevalence": y.mean(),
                 "roc_auc": auc(y, p), "pr_auc": avg_precision(y, p), "brier": brier(y, p)}
            r["roc_auc_ci_low"], r["roc_auc_ci_high"] = ci(boot_auc[m])
            pr_b = np.array([avg_precision(y[i], p[i]) for i in boot_idx])
            r["pr_auc_ci_low"], r["pr_auc_ci_high"] = ci(pr_b)
            br_b = np.array([brier(y[i], p[i]) for i in boot_idx])
            r["brier_ci_low"], r["brier_ci_high"] = ci(br_b)
            if prev_model:
                diff = boot_auc[m] - boot_auc[prev_model]
                r["delta_auc_vs"] = prev_model
                r["delta_auc"] = r["roc_auc"] - auc(y, preds[prev_model])
                r["delta_auc_ci_low"], r["delta_auc_ci_high"] = ci(diff)
            rows.append(r)
            prev_model = m
    res = pd.DataFrame(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"{tag}.csv", index=False)
    d.to_csv(OUT / f"{tag}_pitches.csv", index=False)

    def fmt(v, lo, hi):
        return f"{v:.2f} [{lo:.2f}, {hi:.2f}]"

    table = pd.DataFrame({
        "outcome": res["outcome"], "model": res["model"],
        "ROC-AUC [95% CI]": [fmt(*r) for r in res[["roc_auc", "roc_auc_ci_low", "roc_auc_ci_high"]].to_numpy()],
        "ΔAUC vs previous [95% CI]": ["—" if pd.isna(r[0]) else f"{r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]"
                                       for r in res.reindex(columns=["delta_auc", "delta_auc_ci_low", "delta_auc_ci_high"]).to_numpy()],
        "PR-AUC [95% CI]": [fmt(*r) for r in res[["pr_auc", "pr_auc_ci_low", "pr_auc_ci_high"]].to_numpy()],
        "prevalence": res["prevalence"].round(2),
        "Brier [95% CI]": [fmt(*r) for r in res[["brier", "brier_ci_low", "brier_ci_high"]].to_numpy()],
    })
    head = ("**PLACEHOLDER RUN: random scores and SHUFFLED outcomes. Tests the code only; the numbers mean nothing.**\n\n"
            if args.placeholder else "Exploratory (n = 56 pitches); no causal claims.\n\n")
    md = (f"# RQ2: {tag}\n\n{head}"
          f"Window: {' + '.join(WINDOWS[args.window])}. Data: {info['faces']} faces, {info['shots']} shots, "
          f"{info['founders_kept']} of {info['founders']} founders with ≥ {MIN_SHOTS} shots, "
          f"{len(d)} pitches. Season-aware CV (5 folds), L2 logistic regression (C = {C_REG:g}); "
          f"CIs from {N_BOOT} pitch bootstrap samples.\n\n{to_md(table)}\n")
    (OUT / f"{tag}.md").write_text(md)
    print(md)
    print(f"wrote {(OUT / tag).relative_to(ROOT)}.csv, _pitches.csv and .md")


if __name__ == "__main__":
    main()
