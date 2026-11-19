"""Error analysis: where do the models fail?

For every model run in the prediction files, reports accuracy and macro-F1 split by
the talking / turned / occluded tags, image sharpness and face size, plus per-class
recall and the confusion matrix. Runs with several seeds (Tip-Adapter, linear probe
draws) are scored per seed and shown as mean ± SD.

    uv run python scripts/error_analysis.py --split validation data/predictions/fake/*.csv
    uv run python scripts/error_analysis.py --split test_random  <prediction files>

Writes CSVs and a Markdown summary to data/results/error_analysis/<split>/.
Confidence intervals come from evaluate.py (founder bootstrap); this script does not
compute them. Subgroups under MIN_N faces are flagged as too small to read.
"""

import argparse
from pathlib import Path

import pandas as pd

from predictions import (CLASSES, ROOT, RUN_KEYS, SPLITS, load_faces,
                         load_predictions, macro_f1, run_label, to_md)

FACTORS = {
    "talking": {0: "not talking", 1: "talking"},
    "turned": {0: "facing camera", 1: "turned"},
    "occluded": {0: "not occluded", 1: "occluded"},
    "sharpness": None,  # blurry / medium / sharp tertiles
    "face_size": None,  # small / medium / large tertiles
}
MIN_N = 30


def subgroup_scores(d: pd.DataFrame) -> list[dict]:
    """Scores of one seed of one run, overall and per subgroup."""
    rows = [{"factor": "all", "level": "all", "n": len(d),
             "accuracy": (d["pred"] == d["label"]).mean(),
             "macro_F1": macro_f1(d["label"], d["pred"])}]
    for factor, names in FACTORS.items():
        for level, g in d.groupby(factor, observed=True):
            present = [c for c in CLASSES if c in set(g["label"])]
            rows.append({"factor": factor, "level": names[level] if names else str(level),
                         "n": len(g), "accuracy": (g["pred"] == g["label"]).mean(),
                         "macro_F1": macro_f1(g["label"], g["pred"], present)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", nargs="+", type=Path, help="prediction CSV files")
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    faces = load_faces(args.split)
    preds = load_predictions(args.pred)
    d = preds.merge(faces, on="face_id", how="inner")
    if d.empty:
        raise SystemExit(f"no predictions match the {args.split} faces")
    out = args.out or ROOT / "data" / "results" / "error_analysis" / args.split
    out.mkdir(parents=True, exist_ok=True)

    sub_rows, recall_rows, conf_rows = [], [], []
    for keys, run in d.groupby(RUN_KEYS, sort=False):
        info = dict(zip(RUN_KEYS, keys))
        label = run_label(info)
        missing = len(faces) - run.groupby("seed")["face_id"].nunique().min()
        if missing:
            print(f"warning: {label} has no prediction for {missing} {args.split} faces")
        for seed, s in run.groupby("seed"):
            for r in subgroup_scores(s):
                sub_rows.append({"run": label, "seed": seed, **r})
            for c in CLASSES:
                t = s[s["label"] == c]
                recall_rows.append({"run": label, "seed": seed, "class": c,
                                    "n": len(t), "recall": (t["pred"] == c).mean()})
        # Confusion matrix: counts averaged over seeds.
        cm = pd.crosstab(run["label"], run["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        cm = cm / run["seed"].nunique()
        for t in CLASSES:
            conf_rows.append({"run": label, "true": t, **{f"pred_{p}": cm.loc[t, p] for p in CLASSES}})

    sub = (pd.DataFrame(sub_rows)
           .groupby(["run", "factor", "level"], sort=False)
           .agg(n=("n", "first"), seeds=("seed", "nunique"),
                acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                f1_mean=("macro_F1", "mean"), f1_sd=("macro_F1", "std"))
           .reset_index())
    sub["too_small"] = sub["n"] < MIN_N
    recall = (pd.DataFrame(recall_rows).groupby(["run", "class"], sort=False)
              .agg(n=("n", "first"), recall_mean=("recall", "mean"), recall_sd=("recall", "std"))
              .reset_index())
    conf = pd.DataFrame(conf_rows)

    sub.to_csv(out / "by_subgroup.csv", index=False)
    recall.to_csv(out / "recall_by_class.csv", index=False)
    conf.to_csv(out / "confusion.csv", index=False)

    # Markdown summary: one row per subgroup, one column per run (macro-F1).
    def cell(r):
        sd = "" if pd.isna(r["f1_sd"]) else f" ± {r['f1_sd']:.2f}"
        flag = " *" if r["too_small"] else ""
        return f"{r['f1_mean']:.2f}{sd}{flag}"

    sub["cell"] = sub.apply(cell, axis=1)
    runs = list(dict.fromkeys(sub["run"]))  # models in the order the files were given
    # Rows in a fixed order: all, then each factor's levels low → high.
    order = {("all", "all"): 0}
    for factor, names in FACTORS.items():
        levels = names.values() if names else (
            ["blurry", "medium", "sharp"] if factor == "sharpness" else ["small", "medium", "large"])
        for lv in levels:
            order[(factor, lv)] = len(order)
    wide = sub.pivot_table(index=["factor", "level", "n"], columns="run", values="cell",
                           aggfunc="first").reset_index()
    wide = (wide.assign(_o=[order[(f, lv)] for f, lv in zip(wide["factor"], wide["level"])])
            .sort_values("_o")[["factor", "level", "n", *runs]])
    rec = recall.pivot_table(index="class", columns="run", values="recall_mean").reindex(
        index=CLASSES, columns=runs).round(2)
    md = [f"# Error analysis: {args.split}", "",
          f"Macro-F1 (mean ± SD over seeds). `*` = fewer than {MIN_N} faces, too small to read.", "",
          to_md(wide), "",
          "## Recall by class", "",
          to_md(rec, index=True), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"\nwrote {out.relative_to(ROOT)}/ by_subgroup.csv, recall_by_class.csv, confusion.csv, summary.md")


if __name__ == "__main__":
    main()
