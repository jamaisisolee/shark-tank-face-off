"""Evaluate prediction files: one scorer for every method (NEXT_STEPS Phase 1, Alissa).

For every model run in the given prediction files, on one or more evaluation sets:

  - macro-F1 (primary) and accuracy
  - per-class precision, recall and F1
  - confusion matrix (counts averaged over seeds)
  - 95% confidence intervals from a bootstrap that resamples FOUNDERS (faces of the same
    founder are not independent; the test set has only 27 founders)
  - for runs with several seeds (Tip-Adapter / probe support draws): mean and SD over seeds;
    the bootstrap CI is for the seed-averaged score
  - optional paired difference against a reference run (--ref), with its own founder
    bootstrap CI, using the same resampled founders for both runs

The Round 1 random test set and the targeted test set are always reported separately.

    uv run python scripts/evaluate.py --split validation data/predictions/<run>.csv
    uv run python scripts/evaluate.py --split test_random test_targeted <files>
    uv run python scripts/evaluate.py --split validation --ref zeroshot <files>

A run is one (method, backbone, view, K); files with a `norm` column (identity
normalisation) get the norm added to the method name, e.g. `tip_adapter+founder`.
Writes data/results/eval/<split>/metrics.csv, per_class.csv, confusion.csv, summary.md.
Test sets are run ONCE, after the GATE (EXECUTION_PLAN.md).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from predictions import CLASSES, ROOT, RUN_KEYS, SPLITS, load_faces, load_predictions, run_label, to_md

N_BOOT = 2000
C = len(CLASSES)


# ---------------------------------------------------------------- metrics from counts
def scores_from_cm(cm: np.ndarray) -> dict:
    """cm[..., true, pred] → macro-F1, accuracy, per-class precision / recall / F1.
    Works on a single 4×4 matrix or a stack of them (leading axes kept).
    A class with no true positives scores F1 = 0 (same rule as predictions.macro_f1)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    n_true, n_pred = cm.sum(-1), cm.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(n_pred > 0, tp / n_pred, 0.0)
        rec = np.where(n_true > 0, tp / n_true, 0.0)
        f1 = np.where(tp > 0, 2 * tp / (n_true + n_pred), 0.0)
    acc = tp.sum(-1) / cm.sum((-2, -1))
    return {"macro_F1": f1.mean(-1), "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def founder_counts(run: pd.DataFrame, founders: list) -> np.ndarray:
    """Confusion counts per seed and founder: array [seed, founder, true, pred]."""
    seeds = sorted(run["seed"].unique())
    f_idx = {f: i for i, f in enumerate(founders)}
    c_idx = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((len(seeds), len(founders), C, C))
    s_idx = {s: i for i, s in enumerate(seeds)}
    np.add.at(cm, (run["seed"].map(s_idx), run["founder_id"].map(f_idx),
                   run["label"].map(c_idx), run["pred"].map(c_idx)), 1)
    return cm


def boot_weights(n_founders: int, n_boot: int, seed: int) -> np.ndarray:
    """How often each founder is drawn in each bootstrap sample: [boot, founder]."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_founders, size=(n_boot, n_founders))
    return np.stack([np.bincount(d, minlength=n_founders) for d in draws]).astype(float)


def boot_macro_f1(cm: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Seed-averaged macro-F1 for every bootstrap sample. cm [seed, founder, 4, 4]."""
    resampled = np.einsum("bf,sftp->bstp", w, cm)  # [boot, seed, 4, 4]
    return scores_from_cm(resampled)["macro_F1"].mean(axis=1)


def ci(x: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


# ---------------------------------------------------------------- main
def evaluate_split(preds: pd.DataFrame, split: str, ref: str | None, n_boot: int, out: Path) -> str:
    faces = load_faces(split)
    d = preds.merge(faces[["face_id", "founder_id", "label"]], on="face_id", how="inner")
    if d.empty:
        raise SystemExit(f"no predictions match the {split} faces")
    founders = sorted(faces["founder_id"].unique())
    w = boot_weights(len(founders), n_boot, seed=0)  # same founders resampled for every run

    metric_rows, class_rows, conf_rows, boots = [], [], [], {}
    for keys, run in d.groupby(RUN_KEYS, sort=False):
        info = dict(zip(RUN_KEYS, keys))
        label = run_label(info)
        if run.duplicated(["seed", "face_id"]).any():
            raise SystemExit(f"[{split}] {label}: duplicate prediction for a seed and face")
        n_faces = run.groupby("seed")["face_id"].nunique()
        if (n_faces != len(faces)).any():
            raise SystemExit(f"[{split}] {label}: scores {n_faces.min()}–{n_faces.max()} of {len(faces)} faces")
        cm = founder_counts(run, founders)
        per_seed = scores_from_cm(cm.sum(axis=1))  # [seed, ...]
        b = boot_macro_f1(cm, w)
        boots[label] = b
        lo, hi = ci(b)
        metric_rows.append({
            "run": label, **info, "n_faces": int(n_faces.max()), "n_founders": run["founder_id"].nunique(),
            "n_seeds": len(n_faces),
            "macro_F1": per_seed["macro_F1"].mean(), "macro_F1_sd_seeds": per_seed["macro_F1"].std(ddof=1) if len(n_faces) > 1 else np.nan,
            "macro_F1_ci_low": lo, "macro_F1_ci_high": hi,
            "accuracy": per_seed["accuracy"].mean(),
            "accuracy_sd_seeds": per_seed["accuracy"].std(ddof=1) if len(n_faces) > 1 else np.nan,
        })
        for i, c in enumerate(CLASSES):
            class_rows.append({"run": label, "class": c, "n": int(cm[0, :, i].sum()),
                               **{f"{m}_mean": per_seed[m][:, i].mean() for m in ("precision", "recall", "f1")},
                               **{f"{m}_sd": per_seed[m][:, i].std(ddof=1) if len(n_faces) > 1 else np.nan
                                  for m in ("precision", "recall", "f1")}})
        mean_cm = cm.sum(axis=1).mean(axis=0)
        for i, t in enumerate(CLASSES):
            conf_rows.append({"run": label, "true": t, **{f"pred_{p}": mean_cm[i, j] for j, p in enumerate(CLASSES)}})

    m = pd.DataFrame(metric_rows)
    if ref:
        refs = [r for r in m["run"] if r == ref or r.split(" ")[0] == ref]
        if len(refs) != 1:
            raise SystemExit(f"--ref {ref!r} must match exactly one run; runs are: {list(m['run'])}")
        rb = boots[refs[0]]
        base = m.set_index("run")["macro_F1"]
        m["diff_vs_ref"] = m["run"].map(lambda r: base[r] - base[refs[0]])
        lo_hi = {r: ci(boots[r] - rb) for r in m["run"]}
        m["diff_ci_low"] = m["run"].map(lambda r: lo_hi[r][0])
        m["diff_ci_high"] = m["run"].map(lambda r: lo_hi[r][1])
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "metrics.csv", index=False)
    pc = pd.DataFrame(class_rows)
    pc.to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(out / "confusion.csv", index=False)

    # ---- Markdown summary
    def f1_cell(r):
        sd = "" if pd.isna(r["macro_F1_sd_seeds"]) else f" ± {r['macro_F1_sd_seeds']:.3f}"
        return f"{r['macro_F1']:.3f}{sd} [{r['macro_F1_ci_low']:.3f}, {r['macro_F1_ci_high']:.3f}]"

    table = pd.DataFrame({"run": m["run"], "seeds": m["n_seeds"],
                          "macro-F1 ± SD over seeds [95% CI]": m.apply(f1_cell, axis=1),
                          "accuracy": m["accuracy"].round(3)})
    if ref:
        table[f"Δ vs {refs[0]} [95% CI]"] = [
            "—" if r == refs[0] else f"{100 * dv:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            for r, dv, lo, hi in zip(m["run"], m["diff_vs_ref"], m["diff_ci_low"], m["diff_ci_high"])]
    rec = pc.pivot_table(index="run", columns="class", values="recall_mean", sort=False)[CLASSES].round(2)
    prec = pc.pivot_table(index="run", columns="class", values="precision_mean", sort=False)[CLASSES].round(2)
    counts = faces["label"].value_counts().reindex(CLASSES).to_dict()
    md = "\n".join([
        f"# Evaluation: {split}", "",
        f"{len(faces)} faces from {len(founders)} founders; class counts {counts}. "
        f"95% CIs: {n_boot} bootstrap samples of founders; for multi-seed runs the CI is for the "
        "seed-averaged macro-F1. Δ in F1 points." if ref else
        f"{len(faces)} faces from {len(founders)} founders; class counts {counts}. "
        f"95% CIs: {n_boot} bootstrap samples of founders; for multi-seed runs the CI is for the "
        "seed-averaged macro-F1.", "",
        to_md(table), "",
        "## Recall by class", "", to_md(rec, index=True), "",
        "## Precision by class", "", to_md(prec, index=True), "",
    ])
    (out / "summary.md").write_text(md)
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", nargs="+", type=Path, help="prediction CSV files")
    ap.add_argument("--split", nargs="+", required=True, choices=list(SPLITS))
    ap.add_argument("--ref", default=None, help="reference run (full label or method name) for paired differences")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default data/results/eval)")
    args = ap.parse_args()

    preds = load_predictions(args.pred)
    for split in args.split:
        out = (args.out or ROOT / "data" / "results" / "eval") / split
        print(evaluate_split(preds, split, args.ref, args.n_boot, out))
        print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/ metrics.csv, per_class.csv, confusion.csv, summary.md\n")


if __name__ == "__main__":
    main()
