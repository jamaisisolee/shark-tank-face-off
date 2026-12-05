"""Figures for the final report (paper_final/): the poster v3 charts redrawn for the CVPR page.

    uv run python scripts/plot_poster.py   # once: writes the face crops figures/poster/img_*.jpg
    uv run python scripts/plot_paper.py    # writes paper_final/figures/*.pdf
    uv run python scripts/plot_paper.py --public   # writes paper_final_public/figures/*.pdf

Inputs: the committed result tables in results/tables (including paper_figure_inputs.json, the
numbers printed in Fig. 1 and Fig. A2), the label manifest in annotations/, and, for the feature map
only, the CLIP features in data/ (git-ignored; without them that one figure is skipped). Nothing is
fitted or selected here. Face crops come from copyrighted footage, so the teaser and error figures
with faces are written only to the git-ignored paper_final/ folder. With --public, every face image
is replaced by an empty placeholder of the same size, for the committed paper_final_public/ copy,
and a PNG of each figure is also written to results/figures/report/. From a fresh clone,
--public rebuilds every report figure except the feature map.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT  # noqa: E402

PUBLIC = "--public" in sys.argv   # face images replaced by placeholders (copyright)
OUT = ROOT / ("paper_final_public" if PUBLIC else "paper_final") / "figures"
TABLES = ROOT / "results" / "tables"
POSTER = ROOT / "figures" / "poster"     # face crops (git-ignored, copyrighted)
FIGURE_INPUTS = TABLES / "paper_figure_inputs.json"   # committed numbers for Fig. 1 and Fig. A2
RESULTS_PNG = ROOT / "results" / "figures" / "report"  # --public: PNG copies for the results folder
FEATURES = ROOT / "data" / "features" / "clip_ViT-B-16_face.npy"   # private; feature map only
VENDOR = ROOT / "docs" / "vendor"

COL, TEXT = 3.28, 6.875   # CVPR 2026 column and text width, inches

# Poster v3 palette (scripts/plot_poster_v3.py).
INK, MUTED, GRID = "#111111", "#555555", "#E2DDD3"
TEAL_DEEP, TEAL, SAND, SAND_LIGHT, GREY = "#1F6E78", "#4FB3BF", "#BCAE93", "#D8CDB5", "#A3A49C"
SAND_TEXT = "#8A7650"     # sand is too light for text on white
EXPR = {"neutral": SAND, "happy": TEAL_DEEP, "surprised": TEAL, "negative": INK}
PERSON = ["#1F6E78", "#E2685A", "#D9A520", "#8B63D6", "#3F7FBF", "#5E9B47"]
OTHER = "#D6D1C6"

S, M, L = 6.5, 7.0, 7.5   # label sizes in pt: small (ticks), medium (labels), large (values, titles)


def style() -> None:
    for f in ["hanken-regular.ttf", "hanken-semibold.ttf", "hanken-extrabold.ttf"]:
        font_manager.fontManager.addfont(str(VENDOR / f))
    plt.rcParams.update({
        "font.family": ["Hanken Grotesk", "DejaVu Sans"], "font.size": M, "text.color": INK,
        "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
        "xtick.labelsize": S, "ytick.labelsize": S, "axes.labelsize": S,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0, "xtick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
        "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "none",
        "savefig.pad_inches": 0.01,
    })


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", dpi=600)
    if PUBLIC:  # a PNG copy of every public figure, viewable on GitHub in results/figures/report/
        RESULTS_PNG.mkdir(parents=True, exist_ok=True)
        fig.savefig(RESULTS_PNG / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def minus(s: str) -> str:
    return s.replace("-", "−")


def axes_in(fig, x: float, y: float, w: float, h: float):
    """Axes placed in inches from the figure's bottom-left corner."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes((x / fw, y / fh, w / fw, h / fh))


def show(ax, img: np.ndarray | None, edge: str = "#CFC8BA", lw: float = 0.6) -> None:
    if img is None:  # --public: a placeholder of the same size instead of the copyrighted frame
        ax.set_facecolor("#EFEBE4")
        ax.text(0.5, 0.5, "image removed\n(copyright)", ha="center", va="center", fontsize=S - 1,
                color=MUTED, linespacing=1.0, transform=ax.transAxes)
    else:
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True), sp.set_color(edge), sp.set_linewidth(lw)


def load_img(path: Path, rgb: bool = False) -> np.ndarray | None:
    """The image as an array (alpha dropped if rgb); None with --public, so no frame is ever drawn."""
    if PUBLIC:
        return None
    img = np.asarray(Image.open(path))
    return img[..., :3] if rgb else img


def headline(split: str) -> pd.DataFrame:
    rows = [pd.read_csv(TABLES / "eval" / g / split / "metrics.csv")
            for g in ["headline", "linear_probe", "tip_adapter"]]
    d = pd.concat(rows)
    return d[~d["run"].duplicated()].set_index("run")


# ----------------------------------------------------------------------------- main-text figures

def fig_teaser() -> None:
    """Page-1 teaser: (a) CLIP similarity follows the person; (b) the label-free fix, on pixels."""
    hero = json.loads(FIGURE_INPUTS.read_text())["hero"]
    imgs = {k: load_img(POSTER / f"img_{k}.jpg") for k in
            ["me_surprised", "me_happy", "other_happy", "mean", "diff_happy"]}
    s, gap_a, gap_b, h = 0.86, 0.46, 0.22, 1.42
    fig = plt.figure(figsize=(TEXT, h))
    y0 = 0.29
    # (a) three faces, cosine in the gaps
    xa = [0.0, s + gap_a, 2 * (s + gap_a)]
    for x, key in zip(xa, ["me_surprised", "me_happy", "other_happy"]):
        show(axes_in(fig, x, y0, s, s), imgs[key])
    for x, lab in zip(xa, ["founder A · surprised", "founder A · happy", "founder B · happy"]):
        fig.text((x + s / 2) / TEXT, (y0 - 0.06) / h, lab, ha="center", va="top", fontsize=S, color=INK)
    for x, v, lab, col in [(xa[0] + s, hero["example_me_happy_vs_me_surprised"], "same\nperson", TEAL_DEEP),
                           (xa[1] + s, hero["example_me_happy_vs_other_happy"], "same\nexpression", SAND_TEXT)]:
        cx = (x + gap_a / 2) / TEXT
        fig.text(cx, (y0 + s / 2 + 0.04) / h, f"{v:.2f}", ha="center", va="bottom", fontsize=L + 1,
                 fontweight="semibold", color=col)
        fig.text(cx, (y0 + s / 2 - 0.0) / h, lab, ha="center", va="top", fontsize=S - 0.5, color=MUTED,
                 linespacing=0.95)
    fig.text(0.0, (y0 + s + 0.07) / h, "(a) CLIP cosine similarity: the person outweighs the expression",
             fontsize=L, fontweight="semibold", va="bottom")
    # (b) face − founder mean = residual
    xb0 = 3 * s + 2 * gap_a + 0.20
    xb = [xb0, xb0 + s + gap_b, xb0 + 2 * (s + gap_b)]
    show(axes_in(fig, xb[0], y0, s, s), imgs["me_happy"])
    show(axes_in(fig, xb[1], y0, s, s), imgs["mean"])
    show(axes_in(fig, xb[2], y0, s, s), imgs["diff_happy"], edge=TEAL_DEEP, lw=1.6)
    for x, sym in [(xb[0] + s, "−"), (xb[1] + s, "=")]:
        fig.text((x + gap_b / 2) / TEXT, (y0 + s / 2) / h, sym, ha="center", va="center", fontsize=14, color=INK)
    n = hero["n_unlabelled_in_mean"]
    for x, lab, col in [(xb[0], "founder A · happy", INK),
                        (xb[1], f"A's mean face\n({n} unlabelled frames)", INK),
                        (xb[2], "residual: the expression", TEAL_DEEP)]:
        fig.text((x + s / 2) / TEXT, (y0 - 0.06) / h, lab, ha="center", va="top", fontsize=S, color=col,
                 linespacing=0.95, fontweight="semibold" if col == TEAL_DEEP else "normal")
    fig.text(xb0 / TEXT, (y0 + s + 0.07) / h, "(b) Ours: subtract the founder's mean (no labels needed)",
             fontsize=L, fontweight="semibold", va="bottom", color=TEAL_DEEP)
    save(fig, "teaser")


def fig_pipeline() -> None:
    """Pipeline strip (poster v3 'Pipeline' row), redrawn as one full-width figure."""
    boxes = [
        ("Footage", ["14 episodes", "56 pitches", "29,914 frames"], False),
        ("Faces", ["SCRFD + ArcFace", "46,051 faces", "79% good quality"], False),
        ("Founders", ["Sharks removed", "90 founders", "16,792 faces"], False),
        ("Labels", ["human + pre-label", "Round 1: 2 humans", "2,054 adjudicated"], False),
        ("CLIP ViT-B/16", ["frozen encoder", "1.5× face crop", "feature f(x)"], False),
        ("− founder mean", ["ours, no labels:", "mean of the", "founder's faces"], True),
        ("Classifiers", ["zero-shot CLIP", "Tip-Adapter, probe", "EmoNet → stack"], False),
        ("Evaluation", ["unseen founders", "macro-F1", "founder bootstrap"], False),
    ]
    h = 0.74
    fig = plt.figure(figsize=(TEXT, h))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, TEXT), ax.set_ylim(0, h), ax.axis("off")
    n, arrow = len(boxes), 0.075
    w = (TEXT - 0.01 - arrow * (n - 1)) / n
    for i, (title, lines, dark) in enumerate(boxes):
        x = 0.005 + i * (w + arrow)
        ax.add_patch(FancyBboxPatch((x, 0.03), w, h - 0.06, boxstyle="round,pad=0,rounding_size=0.045",
                                    fc=INK if dark else "#F6F3EE", ec=INK if dark else "#B9B1A3", lw=0.6))
        ax.text(x + w / 2, h - 0.12, title, ha="center", va="center", fontsize=M, fontweight="semibold",
                color="white" if dark else (TEAL_DEEP if i == 4 else INK))
        for j, line in enumerate(lines):
            ax.text(x + w / 2, h - 0.27 - 0.135 * j, line, ha="center", va="center", fontsize=S - 0.4,
                    color="#E9E6E0" if dark else MUTED)
        if i < n - 1:
            ax.annotate("", xy=(x + w + arrow - 0.012, h / 2), xytext=(x + w + 0.012, h / 2),
                        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 0.6, "mutation_scale": 6})
    save(fig, "pipeline")


def fig_classes() -> None:
    m = pd.read_csv(ROOT / "annotations" / "four_class" / "manifest.csv")
    m["set"] = np.where(m["split"] != "test", m["split"],
                        np.where(m["selection_group"] == "round1_random", "test (random)", "test (targeted)"))
    sets = ["support", "validation", "test (random)", "test (targeted)"]
    t = pd.crosstab(m["set"], m["label"]).loc[sets, list(EXPR)]
    founders = m.groupby("set")["founder_id"].nunique()
    fig, ax = plt.subplots(figsize=(COL, 1.12))
    y = np.arange(len(sets))[::-1]
    for yi, st in zip(y, sets):
        left, small = 0, []
        for e, col in EXPR.items():
            n = t.loc[st, e]
            ax.barh(yi, n, left=left, height=0.68, color=col, edgecolor="white", lw=0.5)
            if n >= 45:
                ax.text(left + n / 2, yi, str(n), ha="center", va="center", fontsize=S - 0.5,
                        color="white" if col in (TEAL_DEEP, INK) else INK)
            else:  # segment too narrow for its count: print it after the bar instead
                small.append(f"{n} {e}")
            left += n
        note = f"{left:,} · {founders[st]} founders" + (f" ({', '.join(small)})" if small else "")
        ax.text(left + 10, yi, note, va="center", fontsize=S - 0.5, color=MUTED)
    ax.set_yticks(y, sets, fontsize=S)
    ax.set_xlim(0, 1010), ax.set_ylim(-0.5, len(sets) - 0.05)
    ax.set_xticks([])
    ax.spines["left"].set_visible(False), ax.spines["bottom"].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in EXPR.values()]
    labels = ["neutral", "happy", "surprised", "negative (angry, sad, fear)"]
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=4, frameon=False,
               fontsize=S, handlelength=0.9, handleheight=0.9, columnspacing=0.9, handletextpad=0.35)
    fig.subplots_adjust(left=0.2, right=0.995, top=0.83, bottom=0.0)
    save(fig, "classes")


def fig_featuremap() -> None:
    from clip_features import load_features
    from identity_norm import normalise_features
    from plot_feature_map import nn_same, pca_2d
    nums = pd.read_csv(TABLES / "feature_map.csv").set_index("features")
    faces = pd.read_csv(ROOT / "annotations" / "four_class" / "support_pool.csv")
    founder = faces["founder_id"].to_numpy()
    feats, row_of = load_features("ViT-B-16", "face")
    rows_ = row_of[faces["face_id"]].to_numpy()
    top = faces["founder_id"].value_counts().index[:len(PERSON)]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.62), gridspec_kw={"wspace": 0.05})
    panels = [("none", "Raw CLIP features", "Raw CLIP features", INK),
              ("founder", "Founder mean removed (ours)", "Founder mean removed (GATE)", TEAL_DEEP)]
    for ax, (mode, title, key, col) in zip(axes, panels):
        x = normalise_features(feats, row_of, mode)[rows_].astype(np.float64)
        xy, _ = pca_2d(x)
        nn = nn_same(x, founder)
        assert abs(nn - nums.loc[key, "nn_same_person"]) < 1e-6, "feature map numbers changed"
        is_top = np.isin(founder, top)
        ax.scatter(*xy[~is_top].T, s=2.2, c=OTHER, lw=0, zorder=1, rasterized=True)
        for f, pc in zip(top, PERSON):
            msk = founder == f
            ax.scatter(*xy[msk].T, s=6, c=pc, lw=0.25, edgecolors="white", zorder=2, rasterized=True)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color("#CFC8BA"), sp.set_linewidth(0.6)
        ax.set_title(title, loc="left", fontsize=M, pad=3, fontweight="semibold", color=col)
        lo, hi = xy[:, 1].min(), xy[:, 1].max()
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.36 * (hi - lo))
        r = nums.loc[key]
        ax.text(0.04, 0.965, f"nearest face = same person: {nn:.0%}", transform=ax.transAxes, va="top",
                fontsize=S, fontweight="semibold", color=col)
        ax.text(0.04, 0.855, f"variance: founder {r.eta2_founder:.0%}, expression {r.eta2_expression:.0%}",
                transform=ax.transAxes, va="top", fontsize=S - 0.8,
                color=MUTED)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01)
    save(fig, "feature_map")


def fig_kcurve() -> None:
    d = pd.read_csv(TABLES / "eval" / "linear_probe" / "test_targeted" / "metrics.csv")
    d = d[(d["backbone"] == "ViT-B-16") & (d["view"] == "face")]
    zs = d.loc[d["method"] == "zeroshot", "macro_F1"].iloc[0]
    ks = ["1", "4", "8", "16", "32", "all"]
    lines = [("linear_probe+random", "random\nfounder", SAND, (0, (3, 2))),
             ("linear_probe+global", "global\nmean", "#B9B5AC", (0, (1, 1.2))),
             ("linear_probe", "raw", "#7C7F7A", "-"),
             ("linear_probe+founder", "ours", TEAL_DEEP, "-")]
    fig, ax = plt.subplots(figsize=(COL, 1.72))
    x = np.arange(len(ks))
    ax.axhline(zs, color=TEAL, lw=1.1, ls=(0, (1.5, 1.5)), zorder=1)
    ax.text(0, zs + 0.008, f"zero-shot CLIP ≈ Tip-Adapter at every K ({zs:.3f})", fontsize=S - 0.5,
            color=MUTED, va="bottom")
    out = {}
    for method, lab, col, ls in lines:
        s = d[d["method"] == method]
        s = s.set_index(s["K"].astype(str)).loc[ks]
        y, sd = s["macro_F1"].to_numpy(), s["macro_F1_sd_seeds"].fillna(0).to_numpy()
        out[method] = y
        if method != "linear_probe+global":
            ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.15, lw=0, zorder=1)
        ax.plot(x, y, color=col, lw=1.6 if lab == "ours" else 1.0, ls=ls, marker="o",
                ms=3.2 if method != "linear_probe+global" else 0, mec="white", mew=0.5, zorder=3)
        dy = {"ours": 0.004, "raw": -0.012, "global\nmean": -0.06, "random\nfounder": -0.0}.get(lab, 0)
        ax.text(x[-1] + 0.14, y[-1] + dy, lab, va="center", fontsize=S - 0.5, linespacing=0.9,
                color=SAND_TEXT if col == SAND else col, fontweight="semibold" if lab == "ours" else "normal")
    i16 = ks.index("16")
    a, b = out["linear_probe"][i16], out["linear_probe+founder"][i16]
    ax.annotate("", xy=(i16, b - 0.003), xytext=(i16, a + 0.003),
                arrowprops={"arrowstyle": "-|>", "color": TEAL_DEEP, "lw": 0.9, "mutation_scale": 6})
    ax.text(i16 - 0.1, (a + b) / 2, f"+{100 * (b - a):.1f}", ha="right", va="center", fontsize=M,
            fontweight="semibold", color=TEAL_DEEP)
    ax.set_xticks(x, ks)
    ax.set_xlim(-0.2, len(ks) - 1 + 0.95)
    ax.set_ylim(0.18, 0.645)
    ax.set_yticks([.2, .3, .4, .5, .6], [".20", ".30", ".40", ".50", ".60"])
    ax.tick_params(axis="y", colors=MUTED)
    ax.set_xlabel("labelled support faces per class (K)")
    ax.set_ylabel("macro-F1 (targeted test)")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.spines["bottom"].set_bounds(0, len(ks) - 1)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.98, bottom=0.2)
    save(fig, "k_curve")


def fig_leakage() -> None:
    d = pd.read_csv(TABLES / "leakage_norm.csv")
    d = d[d["method"] == "linear_probe"]
    norms = [("none", "none", GREY), ("founder", "founder\n(ours)", TEAL_DEEP),
             ("global", "global\nmean", SAND), ("random", "random\nfounder", SAND_LIGHT)]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.55), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, K in zip(axes, ["16", "all"]):
        s = d[d["K"].astype(str) == K].set_index("norm")
        x = np.arange(len(norms))
        for xi, (nm, _, col) in zip(x, norms):
            v, lo, hi = (100 * s.loc[nm, c] for c in ["inflation", "inflation_ci_low", "inflation_ci_high"])
            ax.bar(xi, v, 0.68, color=col, zorder=2)
            ax.plot([xi, xi], [lo, hi], color=INK, lw=0.7, zorder=3)
            ax.text(xi, max(hi, 0) + 0.4, minus(f"{v:+.1f}"), ha="center", va="bottom", fontsize=S,
                    fontweight="semibold", color=TEAL_DEEP if nm == "founder" else INK)
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(x, [lab for _, lab, _ in norms], fontsize=S - 0.5, linespacing=0.9)
        ax.tick_params(axis="x", length=0, pad=3, colors=INK)
        ax.set_title("K = 16 per class" if K == "16" else "K = all (748 faces)", loc="left", fontsize=M,
                     pad=2, fontweight="semibold")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_ylim(-7.5, 13.5)
    axes[0].set_yticks([-5, 0, 5, 10], ["−5", "0", "5", "10"])
    axes[0].set_ylabel("inflation (F1 points)")
    axes[0].tick_params(axis="y", colors=MUTED)
    axes[1].spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.9, bottom=0.2)
    save(fig, "leakage")


def fig_kappa() -> None:
    d = pd.read_csv(TABLES / "human_vs_model.csv")
    d = d[(d["split"] == "test_random") & d["kappa_one_human"].notna()].set_index("rater")
    rows = [("Human vs human (Jan vs Cecilia)", "Human vs human", INK),
            ("Zero-shot CLIP vs a human (mean of Jan, Cecilia)", "Zero-shot CLIP", TEAL),
            ("EmoNet vs a human (mean of Jan, Cecilia)", "EmoNet", SAND),
            ("Combined model vs a human (mean of Jan, Cecilia)", "Combined model", TEAL_DEEP)]
    fig, ax = plt.subplots(figsize=(COL, 1.18))
    hh = d.loc[rows[0][0]]
    ax.axvspan(hh.kappa_ci_low, hh.kappa_ci_high, color="#ECE6DA", zorder=0, lw=0)
    ax.axvline(hh.kappa_one_human, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=1)
    y = np.arange(len(rows))[::-1]
    for yi, (rater, _, col) in zip(y, rows):
        r = d.loc[rater]
        ax.plot([r.kappa_ci_low, r.kappa_ci_high], [yi, yi], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.scatter([r.kappa_one_human], [yi], s=22, color=col, edgecolor="white", lw=0.6, zorder=3)
        ax.text(r.kappa_ci_high + 0.012, yi, f"{r.kappa_one_human:.2f}", va="center", ha="left",
                fontsize=S, fontweight="semibold", color=INK, zorder=4)
    ax.set_yticks(y, [lab for _, lab, _ in rows], fontsize=S)
    ax.set_xlim(0.15, 0.80)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([.2, .3, .4, .5, .6, .7])
    ax.set_xlabel("Cohen's κ with one annotator (random test, 163 faces)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    fig.subplots_adjust(left=0.24, right=0.99, top=0.99, bottom=0.27)
    save(fig, "kappa")


# ----------------------------------------------------------------------------- appendix figures

RESULT_ROWS = [  # as in scripts/plot_poster.py
    ("emonet", "EmoNet (specialist)", SAND),
    ("zeroshot ViT-B-16 face K=0", "Zero-shot CLIP", TEAL),
    ("tip_adapter ViT-B-16 face K=all", "Tip-Adapter (K = all)", GREY),
    ("linear_probe+zeroshot+founder ViT-B-16 face K=all", "Probe + zero-shot\n+ FMN (ours)", TEAL),
    ("fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all",
     "Combined model\n(stacked, FMN probe)", TEAL_DEEP),
]


def fig_results() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True, gridspec_kw={"wspace": 0.1})
    for ax, split, title in zip(axes, ["test_random", "test_targeted"], ["Random test (186)", "Targeted test (620)"]):
        d = headline(split)
        y = np.arange(len(RESULT_ROWS))[::-1]
        for yi, (run, _, col) in zip(y, RESULT_ROWS):
            r = d.loc[run]
            v, lo, hi = r.macro_F1, r.macro_F1_ci_low, r.macro_F1_ci_high
            ax.barh(yi, v, height=0.64, color=col, zorder=2)
            ax.plot([lo, hi], [yi, yi], color=INK, lw=0.7, zorder=3)
            for xx in (lo, hi):
                ax.plot([xx, xx], [yi - .12, yi + .12], color=INK, lw=0.7, zorder=3)
            ax.text(0.015, yi, f"{v:.3f}".lstrip("0"), va="center", ha="left", fontsize=S,
                    color="white" if col == TEAL_DEEP else INK, fontweight="semibold", zorder=4)
        ax.set_xlim(0, 0.74)
        ax.set_xticks([0, .25, .5], ["0", ".25", ".50"])
        ax.set_title(title, loc="left", fontsize=M, pad=3, fontweight="semibold")
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("macro-F1")
    axes[0].set_yticks(np.arange(len(RESULT_ROWS))[::-1], [lab for _, lab, _ in RESULT_ROWS], fontsize=S,
                       linespacing=0.95)
    fig.subplots_adjust(left=0.31, right=0.99, top=0.92, bottom=0.17)
    save(fig, "results_chart")


def fig_confusion() -> None:
    models = [("zeroshot ViT-B-16 face K=0", "Zero-shot CLIP"), ("emonet", "EmoNet"),
              ("fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all",
               "Combined model")]
    classes = list(EXPR)
    fig, axes = plt.subplots(2, 3, figsize=(5.0, 3.55), gridspec_kw={"wspace": 0.1, "hspace": 0.3})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("teal", ["#FFFFFF", "#CFE6E8", TEAL_DEEP])
    for r, (split, name) in enumerate([("test_random", "Random test"), ("test_targeted", "Targeted test")]):
        c = pd.read_csv(TABLES / "eval" / "headline" / split / "confusion.csv")
        for j, (run, label) in enumerate(models):
            m = c[c["run"] == run].set_index("true").loc[classes, [f"pred_{k}" for k in classes]].to_numpy()
            p = m / m.sum(axis=1, keepdims=True)
            ax = axes[r, j]
            ax.imshow(p, cmap=cmap, vmin=0, vmax=1)
            for a in range(4):
                for b in range(4):
                    ax.text(b, a, f"{p[a, b]:.2f}\n({int(m[a, b])})", ha="center", va="center", fontsize=S - 0.8,
                            color="white" if p[a, b] > 0.55 else INK, linespacing=0.9,
                            fontweight="semibold" if a == b else "normal")
            ax.set_xticks(range(4), ["neu", "hap", "sur", "neg"])
            ax.set_yticks(range(4), ["neutral", "happy", "surprised", "negative"] if j == 0 else [])
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{label} · {name.split()[0].lower()}", fontsize=S, loc="left", pad=3,
                         fontweight="semibold")
            if r == 1:
                ax.set_xlabel("predicted")
        axes[r, 0].set_ylabel("true", labelpad=1)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.95, bottom=0.095)
    save(fig, "confusion")


def fig_errors() -> None:
    talk = json.loads(FIGURE_INPUTS.read_text())["talking"]
    fig = plt.figure(figsize=(COL, 1.55))
    s, y0 = 0.86, 0.38
    for i, name in enumerate(["err_1", "err_2"]):
        x = 0.02 + i * (s + 0.08)
        show(axes_in(fig, x, y0, s, s), load_img(POSTER / "v3" / f"{name}.png", rgb=True))
        fig.text((x + s / 2) / COL, (y0 - 0.04) / 1.55, "talking · neutral\nEmoNet: surprised ✗\nCLIP: neutral ✓",
                 ha="center", va="top", fontsize=S - 0.8, linespacing=1.0)
    ax = axes_in(fig, 2.17, 0.3, 1.08, 0.95)
    groups = [("test_random|talking", "rand.\ntalking"), ("test_random|silent", "rand.\nsilent"),
              ("test_targeted|talking", "targ.\ntalking"), ("test_targeted|silent", "targ.\nsilent")]
    x = np.arange(len(groups))
    for k, (key, col, off) in enumerate([("emonet", SAND, -0.19), ("zeroshot", TEAL_DEEP, 0.19)]):
        v = [100 * talk[g][key] for g, _ in groups]
        ax.bar(x + off, v, 0.36, color=col, label=["EmoNet", "zero-shot CLIP"][k], zorder=2)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=S - 1.2)
    ax.set_xticks(x, [lab for _, lab in groups], fontsize=S - 1.2, linespacing=0.9)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylim(0, 70), ax.set_yticks([0, 20, 40, 60])
    ax.tick_params(axis="y", colors=MUTED, labelsize=S - 1)
    ax.set_ylabel("% neutral faces\ncalled surprised", fontsize=S - 1, linespacing=0.9)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=S - 1.2, loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=2,
              handlelength=0.8, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1)
    save(fig, "errors")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    for f in (fig_teaser, fig_pipeline, fig_classes, fig_featuremap, fig_kcurve, fig_leakage, fig_kappa,
              fig_results, fig_confusion, fig_errors):
        if f is fig_featuremap and not FEATURES.exists():  # the only figure that needs private data/
            print(f"skipped fig_featuremap: needs {FEATURES.relative_to(ROOT)} (git-ignored)")
            continue
        f()


if __name__ == "__main__":
    main()
