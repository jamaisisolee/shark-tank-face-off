"""Charts for poster v3 (A0): the v2 charts redrawn in the poster's palette with larger text.

v2's charts printed their smallest labels at about 4–6 mm (12–18 pt). Here every chart is drawn
at its printed width (259 mm, one poster column) and no label goes below 22 pt (7.8 mm),
so it can be read from about 2 m. Data and numbers are the same as scripts/plot_poster.py; only
style and size change. Text stays as SVG <text> so the poster page sets it in IBM Plex Sans.

    uv run python scripts/plot_poster_v3.py      # writes figures/poster/v3/chart_*.svg

Then build the page and PDF with scripts/build_poster_v3.py.
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clip_features import load_features  # noqa: E402
from identity_diagnostic import eta_squared  # noqa: E402
from identity_norm import normalise_features  # noqa: E402
from plot_feature_map import nn_same, pca_2d  # noqa: E402
from plot_poster import RESULT_ROWS, headline  # noqa: E402
from predictions import ROOT  # noqa: E402

OUT = ROOT / "figures" / "poster" / "v3"
MM = 1 / 25.4          # inches per mm
COL_W = 259            # one poster column, mm

# Poster v2 palette (measured from poster.pdf).
INK, MUTED, GRID = "#111111", "#555555", "#E2DDD3"
TEAL_DEEP, TEAL, SAND, SAND_LIGHT, GREY = "#1F6E78", "#4FB3BF", "#BCAE93", "#D8CDB5", "#A3A49C"
EXPR = {"neutral": SAND, "happy": TEAL_DEEP, "surprised": TEAL, "negative": INK}
PERSON = ["#1F6E78", "#E2685A", "#D9A520", "#8B63D6", "#3F7FBF", "#5E9B47"]
OTHER = "#D6D1C6"

S, M, L = 22, 24, 26   # label sizes in pt: small (ticks), medium (labels), large (values); 22 pt = 7.8 mm


def style() -> None:
    plt.rcParams.update({
        # DejaVu is only used to measure text (it is wider than Plex, so layouts stay safe);
        # the SVG is re-labelled IBM Plex Sans below.
        "font.family": "DejaVu Sans", "font.size": M, "text.color": INK,
        "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
        "xtick.labelsize": S, "ytick.labelsize": M,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.3,
        "xtick.major.width": 1.3, "ytick.major.width": 0, "xtick.major.size": 6,
        "svg.fonttype": "none", "figure.facecolor": "none", "axes.facecolor": "none",
    })


def save(fig, name: str) -> None:
    path = OUT / f"{name}.svg"
    fig.savefig(path, transparent=True)
    plt.close(fig)
    svg = path.read_text()
    svg = re.sub(r"'DejaVu Sans'|DejaVu Sans", "'IBM Plex Sans', sans-serif", svg)
    svg = re.sub(r"<\?xml[^>]*>\s*|<!DOCTYPE[^>]*>\s*", "", svg)   # inlined into HTML
    path.write_text(svg)


def chart_results() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * MM, 192 * MM), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, split, title in zip(axes, ["test_random", "test_targeted"], ["Random test (186)", "Targeted test (620)"]):
        d = headline(split)
        y = np.arange(len(RESULT_ROWS))[::-1]
        for yi, (run, _, col) in zip(y, RESULT_ROWS):
            r = d.loc[run]
            v, lo, hi = r.macro_F1, r.macro_F1_ci_low, r.macro_F1_ci_high
            ax.barh(yi, v, height=0.66, color=col, zorder=2)
            for xs, ys in (([lo, hi], [yi, yi]), ([lo, lo], [yi - .13, yi + .13]), ([hi, hi], [yi - .13, yi + .13])):
                ax.plot(xs, ys, color=INK, lw=1.8, zorder=3, solid_capstyle="butt")
            ax.text(0.018, yi, f"{v:.3f}".lstrip("0"), va="center", ha="left", fontsize=L,
                    color="white" if col == TEAL_DEEP else INK, fontweight="semibold", zorder=4)
        ax.axvline(0.25, color=MUTED, lw=1.3, ls=(0, (3, 3)), zorder=1)
        ax.set_xlim(0, 0.74)
        ax.set_xticks([0, .25, .5], ["0", ".25", ".50"])
        ax.set_title(title, loc="left", fontsize=M, color=INK, pad=12, fontweight="semibold")
        ax.grid(axis="x", color=GRID, lw=1, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("macro-F1", fontsize=S)
    labels = [lab.replace("Combined model\n(probe + CLIP + EmoNet)", "Combined model\n(stacked)")
              .replace("Probe + zero-shot\n+ founder norm (ours)", "Probe + zero-shot\n+ founder mean (ours)")
              for _, lab, _ in RESULT_ROWS]
    axes[0].set_yticks(np.arange(len(RESULT_ROWS))[::-1], labels, fontsize=S, linespacing=1.0)
    fig.subplots_adjust(left=0.375, right=0.985, top=0.91, bottom=0.15)
    save(fig, "chart_results")


def chart_leakage() -> None:
    d = pd.read_csv(ROOT / "results" / "tables" / "leakage_norm.csv")
    d = d[d["method"] == "linear_probe"]
    norms = [("none", "none", GREY), ("founder", "founder\n(ours)", TEAL_DEEP),
             ("global", "global\nmean", SAND), ("random", "random\nfounder", SAND_LIGHT)]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * MM, 172 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, K in zip(axes, ["16", "all"]):
        s = d[d["K"].astype(str) == K].set_index("norm")
        x = np.arange(len(norms))
        for xi, (n, _, col) in zip(x, norms):
            v, lo, hi = (100 * s.loc[n, c] for c in ["inflation", "inflation_ci_low", "inflation_ci_high"])
            ax.bar(xi, v, 0.7, color=col, zorder=2)
            ax.plot([xi, xi], [lo, hi], color=INK, lw=1.8, zorder=3)
            ax.text(xi, max(hi, 0) + 0.5, f"{v:+.1f}".replace("-", "−"), ha="center", va="bottom", fontsize=L,
                    fontweight="semibold", color=TEAL_DEEP if n == "founder" else INK)
        ax.axhline(0, color=INK, lw=1.3)
        ax.set_xticks(x, [lab for _, lab, _ in norms], fontsize=S, linespacing=1.0)
        ax.tick_params(axis="x", length=0, pad=8, colors=INK)
        ax.set_title("16 labels per class" if K == "16" else "all labels", loc="left", fontsize=M, pad=10,
                     fontweight="semibold")
        ax.grid(axis="y", color=GRID, lw=1, zorder=0)
        ax.set_ylim(-7.5, 14.5)
    axes[0].set_yticks([-5, 0, 5, 10], ["−5", "0", "5", "10"])
    axes[0].set_ylabel("free F1 points", fontsize=S)
    axes[0].tick_params(axis="y", colors=MUTED, labelsize=S)
    axes[1].spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.995, top=0.9, bottom=0.2)
    save(fig, "chart_leakage")


def chart_kcurve() -> None:
    d = pd.read_csv(ROOT / "eval" / "linear_probe" / "test_targeted" / "metrics.csv")
    d = d[(d["backbone"] == "ViT-B-16") & (d["view"] == "face")]
    zs = d.loc[d["method"] == "zeroshot", "macro_F1"].iloc[0]
    ks = ["1", "4", "8", "16", "32", "all"]
    lines = [("linear_probe+random", "random\nfounder", SAND, (0, (4, 3))),
             ("linear_probe", "raw", "#7C7F7A", "-"),
             ("linear_probe+founder", "ours", TEAL_DEEP, "-")]
    fig, ax = plt.subplots(figsize=(COL_W * MM, 112 * MM))
    x = np.arange(len(ks))
    ax.axhline(zs, color=TEAL, lw=2.4, ls=(0, (1.5, 2)), zorder=1)
    ax.text(0, zs + 0.013, f"zero-shot CLIP = Tip-Adapter ≈ {zs:.2f}, flat at every K", fontsize=S, color=MUTED,
            va="bottom")
    out = {}
    for method, lab, col, ls in lines:
        s = d[d["method"] == method]
        s = s.set_index(s["K"].astype(str)).loc[ks]
        y, sd = s["macro_F1"].to_numpy(), s["macro_F1_sd_seeds"].fillna(0).to_numpy()
        out[method] = y
        ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.16, lw=0, zorder=1)
        ax.plot(x, y, color=col, lw=3.6 if lab == "ours" else 2.6, ls=ls, marker="o", ms=9, mec="white",
                mew=1.5, zorder=3)
        dy = {"ours": -0.002, "raw": -0.032}.get(lab, 0)
        ax.text(x[-1] + 0.15, y[-1] + dy, lab, va="center", fontsize=S, linespacing=0.95,
                color=col if col != SAND else "#8A7650", fontweight="semibold" if lab == "ours" else "normal")
    i16 = ks.index("16")
    a, b = out["linear_probe"][i16], out["linear_probe+founder"][i16]
    ax.annotate("", xy=(i16, b - 0.004), xytext=(i16, a + 0.004),
                arrowprops={"arrowstyle": "-|>", "color": TEAL_DEEP, "lw": 2.4, "mutation_scale": 24})
    ax.text(i16 - 0.12, (a + b) / 2, f"+{100 * (b - a):.1f}", ha="right", va="center", fontsize=L,
            fontweight="semibold", color=TEAL_DEEP)
    ax.set_xticks(x, ks)
    ax.set_xlim(-0.2, len(ks) - 1 + 1.45)
    ax.set_ylim(0.18, 0.67)
    ax.set_yticks([.2, .3, .4, .5, .6], [".20", ".30", ".40", ".50", ".60"])
    ax.tick_params(axis="y", colors=MUTED, labelsize=S)
    ax.set_xlabel("labelled faces per class (K)", fontsize=S)
    ax.set_ylabel("macro-F1", fontsize=S)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.spines["bottom"].set_bounds(0, len(ks) - 1)
    fig.subplots_adjust(left=0.12, right=0.995, top=0.97, bottom=0.22)
    save(fig, "chart_kcurve")


def chart_kappa() -> None:
    d = pd.read_csv(ROOT / "results" / "tables" / "human_vs_model.csv")
    d = d[(d["split"] == "test_random") & d["kappa_one_human"].notna()].set_index("rater")
    rows = [("Human vs human (Jan vs Cecilia)", "Human vs human", INK),
            ("Zero-shot CLIP vs a human (mean of Jan, Cecilia)", "Zero-shot CLIP", TEAL),
            ("EmoNet vs a human (mean of Jan, Cecilia)", "EmoNet", SAND),
            ("Combined model vs a human (mean of Jan, Cecilia)", "Combined model", TEAL_DEEP)]
    fig, ax = plt.subplots(figsize=(COL_W * MM, 124 * MM))
    hh = d.loc[rows[0][0]]
    ax.axvspan(hh.kappa_ci_low, hh.kappa_ci_high, color="#ECE6DA", zorder=0)
    ax.axvline(hh.kappa_one_human, color=INK, lw=1.3, ls=(0, (3, 3)), zorder=1)
    y = np.arange(len(rows))[::-1]
    for yi, (rater, _, col) in zip(y, rows):
        r = d.loc[rater]
        ax.plot([r.kappa_ci_low, r.kappa_ci_high], [yi, yi], color=col, lw=4.5, solid_capstyle="round", zorder=2)
        ax.scatter([r.kappa_one_human], [yi], s=380, color=col, edgecolor="white", lw=2.5, zorder=3)
        ax.text(r.kappa_one_human, yi + 0.27, f"{r.kappa_one_human:.2f}", va="bottom", ha="center",
                fontsize=M, fontweight="semibold", color=INK, zorder=4)
    ax.set_yticks(y, [lab for _, lab, _ in rows], fontsize=M)
    ax.set_xlim(0.15, 0.78)
    ax.set_ylim(-0.5, len(rows) - 0.1)
    ax.set_xticks([.2, .3, .4, .5, .6, .7])
    ax.set_xlabel("Cohen's κ with one annotator (0 = chance, 1 = perfect)", fontsize=S)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=1, zorder=0)
    fig.subplots_adjust(left=0.27, right=0.99, top=0.99, bottom=0.22)
    save(fig, "chart_kappa")


def chart_featuremap() -> None:
    faces = pd.read_csv(ROOT / "annotations" / "four_class" / "support_pool.csv")
    founder = faces["founder_id"].to_numpy()
    feats, row_of = load_features("ViT-B-16", "face")
    rows_ = row_of[faces["face_id"]].to_numpy()
    top = faces["founder_id"].value_counts().index[:len(PERSON)]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * MM, 132 * MM), gridspec_kw={"wspace": 0.06})
    for ax, mode, title in zip(axes, ["none", "founder"], ["Raw CLIP features", "Founder's average removed"]):
        x = normalise_features(feats, row_of, mode)[rows_].astype(np.float64)
        xy, _ = pca_2d(x)
        nn = nn_same(x, founder)
        is_top = np.isin(founder, top)
        ax.scatter(*xy[~is_top].T, s=30, c=OTHER, lw=0, zorder=1)
        for f, col in zip(top, PERSON):
            m = founder == f
            ax.scatter(*xy[m].T, s=80, c=col, lw=0.8, edgecolors="white", zorder=2)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color("#CFC8BA"), sp.set_linewidth(1.3)
        ax.set_title(title, loc="left", fontsize=M, pad=10, fontweight="semibold")
        lo, hi = xy[:, 1].min(), xy[:, 1].max()
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.27 * (hi - lo))
        ax.text(0.04, 0.965, f"nearest face = same person: {nn:.0%}", transform=ax.transAxes, va="top",
                fontsize=S, fontweight="semibold", color=TEAL_DEEP if mode == "founder" else INK)
        _ = eta_squared  # (variance shares are quoted from stats.json in the caption)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01)
    save(fig, "chart_featuremap")


def chart_classes() -> None:
    m = pd.read_csv(ROOT / "annotations" / "four_class" / "manifest.csv")
    m["set"] = np.where(m["split"] != "test", m["split"],
                        np.where(m["selection_group"] == "round1_random", "test (random)", "test (targeted)"))
    sets = ["support", "validation", "test (random)", "test (targeted)"]
    t = pd.crosstab(m["set"], m["label"]).loc[sets, list(EXPR)]
    founders = m.groupby("set")["founder_id"].nunique()
    fig, ax = plt.subplots(figsize=(COL_W * MM, 86 * MM))
    y = np.arange(len(sets))[::-1]
    for yi, s in zip(y, sets):
        left = 0
        for e, col in EXPR.items():
            n = t.loc[s, e]
            ax.barh(yi, n, left=left, height=0.7, color=col, edgecolor="white", lw=1.5)
            if n >= 60:
                ax.text(left + n / 2, yi, str(n), ha="center", va="center", fontsize=S,
                        color="white" if col in (TEAL_DEEP, INK) else INK)
            left += n
        ax.text(left + 12, yi, f"{left:,} · {founders[s]} founders", va="center", fontsize=S, color=MUTED)
    ax.set_yticks(y, sets, fontsize=S)
    ax.set_xlim(0, 1120)
    ax.set_xticks([])
    ax.spines["left"].set_visible(False), ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=0.25, right=0.995, top=0.98, bottom=0.02)
    save(fig, "chart_classes")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    for f in (chart_results, chart_leakage, chart_kcurve, chart_kappa, chart_featuremap, chart_classes):
        f()
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
