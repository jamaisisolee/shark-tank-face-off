"""Identity-normalisation figure and table (B2.2): none vs founder vs global vs random founder.

Analysis of existing Phase 3 test results only (no new choices, nothing re-scored):
  eval/tip_adapter/test_{random,targeted}/metrics.csv
  eval/linear_probe/test_{random,targeted}/metrics.csv
ViT-B/16, face crop, K in {16, all}. Whiskers = 95% founder-bootstrap CI (macro_F1_ci_low/high).
K = 16 values are the mean over 10 support draws; K = all is one draw.

    uv run python scripts/plot_identity_norm.py

Writes figures/identity_norm.pdf/.png and results/tables/identity_norm.{csv,tex,md}.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT, to_md  # noqa: E402

EVAL = ROOT / "eval"
FIG = ROOT / "figures" / "identity_norm"
RES = ROOT / "results" / "tables"
SPLITS = [("test_random", "Random test"), ("test_targeted", "Targeted test")]
SETTINGS = [  # (base method, K, short label for plot, label for table)
    ("linear_probe", "16", "Probe\nK=16", "Linear probe, $K = 16$"),
    ("linear_probe", "all", "Probe\nK=all", "Linear probe, $K = $ all"),
    ("linear_probe+zeroshot", "16", "Probe+ZS\nK=16", "Probe + ZS, $K = 16$"),
    ("linear_probe+zeroshot", "all", "Probe+ZS\nK=all", "Probe + ZS, $K = $ all"),
    ("tip_adapter", "16", "Tip-Adapter\nK=16", "Tip-Adapter, $K = 16$"),
    ("tip_adapter", "all", "Tip-Adapter\nK=all", "Tip-Adapter, $K = $ all"),
]
NORMS = [("none", "none", "#8a8985"), ("founder", "founder (ours)", "#2a78d6"),
         ("global", "global mean", "#eb6834"), ("random", "random founder", "#1baf7a")]


def collect() -> pd.DataFrame:
    rows = []
    for split, split_label in SPLITS:
        d = pd.concat([pd.read_csv(EVAL / m / split / "metrics.csv", dtype={"K": str})
                       for m in ["tip_adapter", "linear_probe"]]).drop_duplicates("run")
        d = d[(d.backbone == "ViT-B-16") & (d.view == "face")]
        for base, K, short, tex in SETTINGS:
            for norm, _, _ in NORMS:
                method = base if norm == "none" else f"{base}+{norm}"
                r = d[(d.method == method) & (d.K == K)]
                assert len(r) == 1, (split, method, K)
                r = r.iloc[0]
                rows.append({"split": split, "split_label": split_label, "setting": short,
                             "setting_tex": tex, "base": base, "K": K, "norm": norm,
                             "macro_F1": r.macro_F1, "sd_seeds": r.macro_F1_sd_seeds,
                             "ci_low": r.macro_F1_ci_low, "ci_high": r.macro_F1_ci_high,
                             "n_seeds": r.n_seeds})
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "xtick.color": "#52514e",
                         "ytick.color": "#52514e"})
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 4.4), sharex=True)
    n_set, n_norm, width = len(SETTINGS), len(NORMS), 0.19
    x = np.arange(n_set)
    for ax, (split, title) in zip(axes, SPLITS):
        d = df[df.split == split]
        for j, (norm, label, colour) in enumerate(NORMS):
            r = d[d.norm == norm].set_index("setting").reindex([s[2] for s in SETTINGS])
            y = r.macro_F1.to_numpy()
            err = np.vstack([y - r.ci_low.to_numpy(), r.ci_high.to_numpy() - y])
            xs = x + (j - (n_norm - 1) / 2) * width
            ax.bar(xs, y, width * 0.9, color=colour, label=label, zorder=2)
            ax.errorbar(xs, y, yerr=err, fmt="none", ecolor="#3a3936", elinewidth=0.7,
                        capsize=1.6, zorder=3)
        ax.set_ylim(0, 0.75)
        ax.set_ylabel("Macro-F1")
        ax.set_title(title, fontsize=8.5, loc="left", color="#0b0b0b")
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for i in range(1, n_set):  # separate the three model families lightly
            if i % 2 == 0:
                ax.axvline(i - 0.5, color="#d0cfca", lw=0.6)
    axes[-1].set_xticks(x, [s[2] for s in SETTINGS])
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=7.5,
               title="Identity normalisation", title_fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")


def table(df: pd.DataFrame) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["setting", "setting_tex"]).to_csv(RES / "identity_norm.csv", index=False)

    wide = df.pivot_table(index=["split", "setting_tex"], columns="norm", values="macro_F1",
                          sort=False)[[n for n, _, _ in NORMS]]
    lines = [r"\begin{tabular}{@{}lcccc@{}}", r"  \toprule",
             r"  Setting & none & founder (ours) & global & random founder \\"]
    for split, split_label in SPLITS:
        lines += [r"  \midrule", rf"  \multicolumn{{5}}{{@{{}}l}}{{\emph{{{split_label}}}}} \\"]
        for (s, tex), row in wide.loc[[split]].iterrows():
            row = row.round(3)  # ties are judged on the printed value
            cells = [rf"\textbf{{{v:.3f}}}" if v == row.max() else f"{v:.3f}" for v in row]
            lines.append(f"  {tex} & " + " & ".join(cells) + r" \\")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    (RES / "identity_norm.tex").write_text("\n".join(lines) + "\n")

    md = wide.reset_index().rename(columns={"setting_tex": "setting"})
    md["setting"] = md.setting.str.replace("$", "", regex=False).str.replace(" = ", "=").str.replace("= ", "=")
    (RES / "identity_norm.md").write_text(to_md(md.round(3)) + "\n")


def main() -> None:
    df = collect()
    plot(df)
    table(df)
    print(f"wrote {FIG}.pdf/.png and {RES}/identity_norm.{{csv,tex,md}}")


if __name__ == "__main__":
    main()
