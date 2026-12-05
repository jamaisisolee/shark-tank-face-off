"""Face crop vs wide crop: does showing more of the scene help?

Reads Cecilia's VALIDATION results only (test is never touched):
  - zero-shot CLIP: data/predictions/prompt_tuning_validation.csv, with the original prompts
    and with the best prompt recipe for that crop
  - Tip-Adapter: best setting per K from her Phase 2 grid (data/predictions/phase2/tip_grid.csv,
    tuned prompts)
  - linear probe: best lam per K from data/predictions/linear_probe_validation_grid_<view>[_norm-<norm>].csv,
    probe alone (w_zeroshot = 0; the probe does not use prompts)

For each method / backbone / normalisation / K: best macro-F1 with the face crop, with the
wide crop, and the difference (wide - face, in F1 points). Grid scores are the mean over
the 10 support draws (1 draw for K = all).

    uv run python scripts/crop_compare.py

Writes data/results/crop_compare.csv and .md.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT, to_md  # noqa: E402

PRED = ROOT / "data" / "predictions"
OUT = ROOT / "data" / "results"
BACKBONES = ["RN50", "ViT-B-16"]
NORMS = ["none", "founder"]
KS = ["1", "4", "8", "16", "32", "all"]


def zeroshot_rows():
    p = pd.read_csv(PRED / "prompt_tuning_validation.csv")
    rows = []
    for b in BACKBONES:
        # Two rows per backbone: the original prompts, and the best recipe for each crop view.
        for name, pick in [("zero-shot (original prompts)", lambda g: g[g["recipe"] == "original"]),
                           ("zero-shot (best prompts)", lambda g: g)]:
            r = {"method": name, "backbone": b, "norm": "none", "K": "-"}
            for v in ["face", "wide"]:
                r[v] = pick(p[(p["backbone"] == b) & (p["view"] == v)])["val_macro_F1"].max()
            rows.append(r)
    return rows


def tip_rows():
    g = pd.read_csv(PRED / "phase2" / "tip_grid.csv", dtype={"K": str})
    # Best alpha/beta per backbone x normalisation x K, separately for each view (validation means).
    best = g.groupby(["backbone", "norm", "K", "view"])["macro_F1_mean"].max().unstack("view")
    return [{"method": "Tip-Adapter", "backbone": b, "norm": n, "K": k,
             "face": best.loc[(b, n, k), "face"], "wide": best.loc[(b, n, k), "wide"]}
            for n in NORMS for b in BACKBONES for k in KS if (b, n, k) in best.index]


def grid_rows(method, file_stem, extra=None):
    rows = []
    for norm in NORMS:
        suffix = "" if norm == "none" else f"_norm-{norm}"
        best = {}
        for v in ["face", "wide"]:
            g = pd.read_csv(PRED / f"{file_stem}_{v}{suffix}.csv", dtype={"K": str})
            if extra:
                g = g.query(extra)
            best[v] = g.groupby(["model", "K"])["macro_F1_mean"].max()   # best lambda per backbone x K
        for b in BACKBONES:
            for k in KS:
                if (b, k) in best["face"].index and (b, k) in best["wide"].index:
                    rows.append({"method": method, "backbone": b, "norm": norm, "K": k,
                                 "face": best["face"][(b, k)], "wide": best["wide"][(b, k)]})
    return rows


def main():
    rows = (zeroshot_rows()
            + tip_rows()
            + grid_rows("linear probe", "linear_probe_validation_grid", "w_zeroshot == 0"))   # probe alone
    d = pd.DataFrame(rows)
    d["wide - face (F1 points)"] = (100 * (d["wide"] - d["face"])).round(1)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "crop_compare.csv", index=False)

    show = d.assign(face=d["face"].round(3), wide=d["wide"].round(3))
    wins = (d["wide"] > d["face"]).sum()
    md = ("# Face crop vs wide crop (validation macro-F1)\n\n"
          "Best setting per row, chosen on validation; test never used. "
          "Positive difference = the wide crop is better.\n\n"
          f"Wide crop better in {wins} of {len(d)} rows; "
          f"mean difference {100 * (d['wide'] - d['face']).mean():+.1f} F1 points.\n\n"
          + to_md(show) + "\n")
    (OUT / "crop_compare.md").write_text(md)
    print(md)
    print("wrote data/results/crop_compare.csv and .md")


if __name__ == "__main__":
    main()
