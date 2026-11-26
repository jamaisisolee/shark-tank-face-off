"""K-curve figure (B2.1): test macro-F1 vs number of shots K, face crop.

Analysis of existing Phase 3 test results only (no new choices, nothing re-scored):
  eval/tip_adapter/test_{random,targeted}/metrics.csv
  eval/linear_probe/test_{random,targeted}/metrics.csv

Lines: Tip-Adapter and linear probe, raw and founder-normalised, plus probe + zero-shot +
founder normalisation. Band = +/- SD over the 10 support draws (K = all is one draw, so no
band). Dotted grey line = zero-shot CLIP (same backbone) on the same test set.

    uv run python scripts/plot_k_curve.py

Writes figures/k_curve.pdf/.png (ViT-B/16 only) and figures/k_curve_backbones.pdf/.png
(rows RN50 and ViT-B/16).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT  # noqa: E402

EVAL = ROOT / "eval"
OUT = ROOT / "figures" / "k_curve"
SPLITS = [("test_random", "Random test (186 faces)"), ("test_targeted", "Targeted test (620 faces)")]
KS = ["1", "4", "8", "16", "32", "all"]

# colour = method family, line style = normalisation (solid raw, dashed founder-normalised)
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985"
LINES = [  # (method, label, colour, linestyle, marker)
    ("tip_adapter", "Tip-Adapter", BLUE, "-", "o"),
    ("tip_adapter+founder", "Tip-Adapter + founder norm.", BLUE, "--", "o"),
    ("linear_probe", "Linear probe", ORANGE, "-", "s"),
    ("linear_probe+founder", "Linear probe + founder norm.", ORANGE, "--", "s"),
    ("linear_probe+zeroshot+founder", "Probe + zero-shot + founder norm.", AQUA, "--", "D"),
]


BACKBONE_LABEL = {"RN50": "RN50", "ViT-B-16": "ViT-B/16"}


def load(split: str, backbone: str) -> pd.DataFrame:
    d = pd.concat([pd.read_csv(EVAL / m / split / "metrics.csv", dtype={"K": str})
                   for m in ["tip_adapter", "linear_probe"]]).drop_duplicates("run")
    return d[(d.backbone == backbone) & (d.view == "face")]


def draw_panel(ax, split: str, backbone: str) -> None:
    d = load(split, backbone)
    x = range(len(KS))
    zs = d.loc[d.method == "zeroshot", "macro_F1"].item()
    ax.axhline(zs, color=GREY, ls=":", lw=1.5, zorder=1)
    ax.text(-0.1, zs - 0.018, f"zero-shot {BACKBONE_LABEL[backbone]} = {zs:.3f}",
            color="#52514e", ha="left", va="top", fontsize=7)
    for method, label, colour, ls, marker in LINES:
        r = d[d.method == method].set_index("K").reindex(KS)
        y, sd = r.macro_F1.to_numpy(), r.macro_F1_sd_seeds.fillna(0).to_numpy()
        ax.fill_between(x, y - sd, y + sd, color=colour, alpha=0.12, lw=0, zorder=2)
        ax.plot(x, y, color=colour, ls=ls, lw=1.8, marker=marker, ms=4.5,
                mec="white", mew=0.8, label=label, zorder=3)
    ax.set_xticks(list(x), KS)
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)


def make_figure(backbones: list[str], out: Path) -> None:
    """One row per backbone, one column per test set; shared y-axis."""
    n = len(backbones)
    fig, axes = plt.subplots(n, 2, figsize=(6.9, 0.5 + 2.2 * n), sharey=True, sharex=True,
                             squeeze=False)
    for i, backbone in enumerate(backbones):
        for j, (split, title) in enumerate(SPLITS):
            ax = axes[i, j]
            draw_panel(ax, split, backbone)
            if i == 0:
                ax.set_title(title, fontsize=8.5, color="#0b0b0b")
            if i == n - 1:
                ax.set_xlabel("Shots per class $K$")
        ylabel = "Macro-F1" if n == 1 else f"{BACKBONE_LABEL[backbone]}\nMacro-F1"
        axes[i, 0].set_ylabel(ylabel)
    axes[0, 0].set_ylim(0.15, 0.68)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.01), handlelength=2.6)
    fig.tight_layout(rect=(0, 0.12 / n, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(out.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.pdf/.png")


def main() -> None:
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    make_figure(["ViT-B-16"], OUT)                                   # main-text version
    make_figure(["RN50", "ViT-B-16"], OUT.with_name("k_curve_backbones"))  # both backbones


if __name__ == "__main__":
    main()
