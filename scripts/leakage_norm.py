"""Does identity normalisation reduce leakage? (B2.7; prediction in EXECUTION_PLAN.md, "Post-GATE analyses")

Reads the leakage_check.py runs in data/results/leakage/ (support + validation only, test never used):
  ViT-B-16_face_K{16,all}_a1_b5.5[_<norm>]   probe (primary) and Tip-Adapter at alpha 1, beta 5.5
  ViT-B-16_face_K{16,all}_gate[_founder]     Tip-Adapter at the GATE-selected alpha / beta
Make them with:
    for K in 16 all; do
      for n in none founder global random; do uv run python scripts/leakage_check.py --K $K --norm $n; done
      for n in none founder; do uv run python scripts/leakage_check.py --K $K --norm $n --tip-gate --methods tip_adapter; done
    done
    uv run python scripts/leakage_norm.py

Inflation = random-split minus person-disjoint macro-F1, per seed (same seed = same support draw
and same shuffle for every normalisation). Pre-registered test: at each K, the per-seed difference
(founder inflation - none inflation) has a 95% t-interval over the 10 seeds below 0. Controls
(global, random founder) get the same interval, for comparison.

Writes results/tables/leakage_norm.{csv,md} and figures/leakage_norm.{pdf,png}.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT, to_md  # noqa: E402

SRC = ROOT / "data" / "results" / "leakage"
RES = ROOT / "results" / "tables"
FIG = ROOT / "figures" / "leakage_norm"
KS = ["16", "all"]
NORMS = [("none", "none", "#8a8985"), ("founder", "founder mean (ours)", "#2a78d6"),
         ("global", "global mean", "#eb6834"), ("random", "random founder", "#1baf7a")]
SETTINGS = [  # (method, file tag, display name, norms available)
    ("linear_probe", "a1_b5.5", "Linear probe (primary)", [n for n, _, _ in NORMS]),
    ("tip_adapter", "a1_b5.5", "Tip-Adapter, α = 1, β = 5.5", [n for n, _, _ in NORMS]),
    ("tip_adapter", "gate", "Tip-Adapter, GATE α / β", ["none", "founder"]),
]


def per_seed(K: str, tag: str, norm: str, method: str) -> pd.DataFrame:
    f = SRC / f"ViT-B-16_face_K{K}_{tag}{'' if norm == 'none' else '_' + norm}.csv"
    d = pd.read_csv(f)
    d = d[d["method"] == method].pivot(index="seed", columns="split", values="macro_F1")
    d["inflation"] = d["random"] - d["person_disjoint"]
    return d


def t_ci(x: np.ndarray) -> tuple[float, float]:
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def collect() -> pd.DataFrame:
    rows = []
    for method, tag, name, norms in SETTINGS:
        for K in KS:
            base = per_seed(K, tag, "none", method)
            for norm in norms:
                d = per_seed(K, tag, norm, method)
                assert (d.index == base.index).all()
                diff = (d["inflation"] - base["inflation"]).to_numpy()
                lo, hi = t_ci(d["inflation"].to_numpy())
                dlo, dhi = t_ci(diff) if norm != "none" else (np.nan, np.nan)
                rows.append({"setting": name, "method": method, "tag": tag, "K": K, "norm": norm,
                             "n_seeds": len(d),
                             "person_disjoint": d["person_disjoint"].mean(), "random_split": d["random"].mean(),
                             "inflation": d["inflation"].mean(), "inflation_ci_low": lo, "inflation_ci_high": hi,
                             "delta_inflation_vs_none": diff.mean() if norm != "none" else np.nan,
                             "delta_ci_low": dlo, "delta_ci_high": dhi,
                             "reduces_inflation": bool(dhi < 0) if norm != "none" else None})
    return pd.DataFrame(rows)


def write_md(d: pd.DataFrame) -> None:
    pts = lambda v: f"{100 * v:+.1f}"  # noqa: E731
    md = ["# Does identity normalisation reduce leakage? (B2.7)\n",
          "ViT-B/16 face features, 1,248 support + validation faces, person-disjoint vs random split, 10 seeds "
          "(test never used). Inflation = random-split − person-disjoint macro-F1, in F1 points, mean over seeds "
          "with a 95% t-interval. Δ = inflation minus the `none` inflation, paired by seed. Pre-registered: "
          "founder reduces inflation at a K if the Δ interval is below 0. Tip-Adapter's zero-shot part uses the "
          "frozen GATE prompts.\n"]
    for name in d["setting"].unique():
        s = d[d["setting"] == name]
        t = pd.DataFrame({
            "K": s["K"], "normalisation": s["norm"],
            "person-disjoint": s["person_disjoint"].map("{:.3f}".format),
            "random split": s["random_split"].map("{:.3f}".format),
            "inflation [95% CI]": s.apply(lambda r: f"{pts(r.inflation)} [{pts(r.inflation_ci_low)}, {pts(r.inflation_ci_high)}]", axis=1),
            "Δ vs none [95% CI]": s.apply(lambda r: "—" if r.norm == "none" else
                                         f"{pts(r.delta_inflation_vs_none)} [{pts(r.delta_ci_low)}, {pts(r.delta_ci_high)}]", axis=1)})
        md += [f"## {name}\n", to_md(t) + "\n"]
    (RES / "leakage_norm.md").write_text("\n".join(md))
    print("\n".join(md))


def plot(d: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    p = d[d["method"] == "linear_probe"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5), sharey=True)
    for ax, K in zip(axes, KS):
        s = p[p["K"] == K].set_index("norm").loc[[n for n, _, _ in NORMS]]
        x = np.arange(len(NORMS))
        y = 100 * s["inflation"].to_numpy()
        err = np.vstack([y - 100 * s["inflation_ci_low"], 100 * s["inflation_ci_high"] - y])
        ax.bar(x, y, 0.62, color=[c for _, _, c in NORMS], zorder=2)
        ax.errorbar(x, y, yerr=err, fmt="none", ecolor="#3a3936", elinewidth=0.8, capsize=2, zorder=3)
        ax.axhline(0, color="#52514e", lw=0.7)
        for xi, yi in enumerate(y):
            top = yi + err[1][xi] if yi > 0 else 0  # above the whisker; negative bars: above zero
            ax.text(xi + (0.12 if yi < 0 else 0), top + 0.4, f"{yi:+.1f}", ha="left" if yi < 0 else "center",
                    va="bottom", fontsize=7.5, color="#0b0b0b")
        ax.set_xticks(x, ["none", "founder\nmean\n(ours)", "global\nmean\n(control)", "random\nfounder\n(control)"])
        ax.set_title(f"Linear probe, K = {K}", fontsize=8.5, loc="left", color="#0b0b0b")
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Inflation from a random split\n(macro-F1 points)")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")


def main() -> None:
    d = collect()
    RES.mkdir(parents=True, exist_ok=True)
    d.to_csv(RES / "leakage_norm.csv", index=False)
    write_md(d)
    plot(d)
    print(f"wrote {RES}/leakage_norm.{{csv,md}} and {FIG}.pdf/.png")


if __name__ == "__main__":
    main()
