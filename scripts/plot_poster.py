"""Graphics for the A0 poster (1 Dec): charts in the deck's colours, face images, game answers.

Everything is re-read from finished results; nothing is fitted or selected here.
  charts (vector SVG, text as paths, drawn at their printed size):
    results     test macro-F1 of the main models, random and targeted test, founder-bootstrap CIs
    leakage     B2.7: inflation from a random split, linear probe, per identity normalisation
    kappa       B2.9: kappa with one annotator, models vs the two annotators
    featuremap  B2.6: 2D PCA of the 748 support faces, raw vs founder mean removed, coloured by person
    classes     four-class label counts per set
    kcurve      targeted test, linear probe vs labels per class: raw, founder norm, random-founder control
  talking (in stats.json): how often a neutral face is called "surprised", talking vs silent.
  images (git-ignored, contain TV frames): the hero pair, the pixel illustration of the founder
  mean, and the six "Beat CLIP" faces, with their answers in game.json.
  stats.json: the numbers quoted on the poster that are computed here (cosines, overlap).

    uv run python scripts/plot_poster.py

Writes figures/poster/ (git-ignored: the face images must not be published).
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
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clip_features import load_features  # noqa: E402
from identity_diagnostic import eta_squared  # noqa: E402
from identity_norm import normalise_features  # noqa: E402
from plot_feature_map import nn_same, pca_2d  # noqa: E402
from predictions import ROOT  # noqa: E402

OUT = ROOT / "figures" / "poster"
VENDOR = ROOT / "docs" / "vendor"

# Deck colours (docs/index.html), darkened where a mark sits on white paper.
INK, MUTED, GRID = "#121416", "#5E605F", "#E4DED2"
TEAL_DEEP, TEAL, SAND = "#1F6E78", "#4FB3BF", "#BCAE93"
GREY = "#A3A49C"
EXPR = {"neutral": "#A3A49C", "happy": "#F2C14E", "surprised": "#B48CF0", "negative": "#E2685A"}
PERSON = ["#1F6E78", "#E2685A", "#D9A520", "#8B63D6", "#3F7FBF", "#5E9B47"]  # six founders
OTHER = "#D6D1C6"

MM = 1 / 25.4  # inches per mm: charts are drawn at their printed size


def style() -> None:
    for f in ["hanken-regular.ttf", "hanken-semibold.ttf", "hanken-extrabold.ttf"]:
        font_manager.fontManager.addfont(str(VENDOR / f))
    plt.rcParams.update({
        "font.family": ["Hanken Grotesk", "DejaVu Sans"], "font.size": 22, "text.color": INK,
        "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
        "xtick.major.width": 1.2, "ytick.major.width": 0, "xtick.major.size": 6,
        "svg.fonttype": "path", "figure.facecolor": "none", "axes.facecolor": "none",
    })


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.svg", transparent=True)
    fig.savefig(OUT / f"{name}.png", dpi=110, transparent=False, facecolor="white")
    plt.close(fig)


def headline(split: str) -> pd.DataFrame:
    rows = []
    for group in ["headline", "linear_probe", "tip_adapter"]:
        rows.append(pd.read_csv(ROOT / "eval" / group / split / "metrics.csv"))
    d = pd.concat(rows)
    return d[~d["run"].duplicated()].set_index("run")  # zero-shot is repeated in several tables


RESULT_ROWS = [  # (run in eval/*/metrics.csv, label, colour)
    ("emonet", "EmoNet\n(expression specialist)", SAND),
    ("zeroshot ViT-B-16 face K=0", "Zero-shot CLIP", TEAL),
    ("tip_adapter ViT-B-16 face K=all", "Tip-Adapter (all shots)", GREY),
    ("linear_probe+zeroshot+founder ViT-B-16 face K=all", "Probe + zero-shot\n+ founder norm (ours)", TEAL),
    ("fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all",
     "Combined model\n(probe + CLIP + EmoNet)", TEAL_DEEP),
]


def chart_results() -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(250 * MM, 152 * MM), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    out = {}
    for ax, split, title in zip(axes, ["test_random", "test_targeted"],
                                ["Random test (186)", "Targeted test (620)"]):
        d = headline(split)
        y = np.arange(len(RESULT_ROWS))[::-1]
        for yi, (run, label, col) in zip(y, RESULT_ROWS):
            r = d.loc[run]
            v, lo, hi = r.macro_F1, r.macro_F1_ci_low, r.macro_F1_ci_high
            out[f"{split}|{label.splitlines()[0]}"] = [round(v, 3), round(lo, 3), round(hi, 3)]
            ax.barh(yi, v, height=0.62, color=col, zorder=2)
            ax.plot([lo, hi], [yi, yi], color=INK, lw=1.6, zorder=3, solid_capstyle="butt")
            ax.plot([lo, lo], [yi - .12, yi + .12], color=INK, lw=1.6, zorder=3)
            ax.plot([hi, hi], [yi - .12, yi + .12], color=INK, lw=1.6, zorder=3)
            ax.text(0.015, yi, f"{v:.3f}".lstrip("0"), va="center", ha="left", fontsize=21,
                    color="white" if col in (TEAL_DEEP,) else INK, fontweight="semibold", zorder=4)
        ax.axvline(0.25, color=MUTED, lw=1.2, ls=(0, (3, 3)), zorder=1)
        ax.set_xlim(0, 0.72)
        ax.set_xticks([0, .25, .5], ["0", ".25", ".50"])
        ax.set_title(title, loc="left", fontsize=20, color=INK, pad=12)
        ax.grid(axis="x", color=GRID, lw=1, zorder=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("macro-F1", fontsize=20)
    axes[0].set_yticks(np.arange(len(RESULT_ROWS))[::-1], [lab for _, lab, _ in RESULT_ROWS], fontsize=19.5,
                       linespacing=1.0)
    fig.subplots_adjust(left=0.335, right=0.985, top=0.915, bottom=0.145)
    save(fig, "chart_results")
    return out


def chart_leakage() -> dict:
    d = pd.read_csv(ROOT / "results" / "tables" / "leakage_norm.csv")
    d = d[d["method"] == "linear_probe"]
    norms = [("none", "none", GREY), ("founder", "founder\n(ours)", TEAL_DEEP),
             ("global", "global\nmean", SAND), ("random", "random\nfounder", "#D8CDB5")]
    fig, axes = plt.subplots(1, 2, figsize=(250 * MM, 142 * MM), sharey=True, gridspec_kw={"wspace": 0.08})
    out = {}
    for ax, K in zip(axes, ["16", "all"]):
        s = d[d["K"].astype(str) == K].set_index("norm")
        x = np.arange(len(norms))
        for xi, (n, lab, col) in zip(x, norms):
            v, lo, hi = 100 * s.loc[n, "inflation"], 100 * s.loc[n, "inflation_ci_low"], 100 * s.loc[n, "inflation_ci_high"]
            out[f"K{K}|{n}"] = [round(v, 1), round(lo, 1), round(hi, 1)]
            ax.bar(xi, v, 0.66, color=col, zorder=2)
            ax.plot([xi, xi], [lo, hi], color=INK, lw=1.6, zorder=3)
            top = max(hi, 0)
            ax.text(xi, top + 0.5, f"{v:+.1f}", ha="center", va="bottom", fontsize=21,
                    fontweight="semibold", color=TEAL_DEEP if n == "founder" else INK)
        ax.axhline(0, color=INK, lw=1.2)
        ax.set_xticks(x, [lab for _, lab, _ in norms], fontsize=17.5, linespacing=1.0)
        ax.tick_params(axis="x", length=0, pad=8, colors=INK)
        ax.set_title(f"{'16 labelled faces per class' if K == '16' else 'all labelled faces'}",
                     loc="left", fontsize=21, pad=8)
        ax.grid(axis="y", color=GRID, lw=1, zorder=0)
        ax.set_ylim(-7.5, 13.5)
    axes[0].set_ylabel("free F1 points from\na random split", fontsize=19, linespacing=1.1)
    axes[0].tick_params(axis="y", colors=MUTED)
    axes[1].spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.915, bottom=0.18)
    save(fig, "chart_leakage")
    return out


def chart_kcurve() -> dict:
    """Targeted test, linear probe vs number of labels per class: raw, founder norm, random-founder control."""
    d = pd.read_csv(ROOT / "eval" / "linear_probe" / "test_targeted" / "metrics.csv")
    d = d[(d["backbone"] == "ViT-B-16") & (d["view"] == "face")]
    zs = d.loc[d["method"] == "zeroshot", "macro_F1"].iloc[0]
    ks = ["1", "4", "8", "16", "32", "all"]
    lines = [("linear_probe+random", "random\nfounder", SAND, (0, (4, 3))),
             ("linear_probe", "raw", "#7C7F7A", "-"),
             ("linear_probe+founder", "ours", TEAL_DEEP, "-")]
    fig, ax = plt.subplots(figsize=(250 * MM, 97 * MM))
    x = np.arange(len(ks))
    ax.axhline(zs, color=TEAL, lw=2.2, ls=(0, (1.5, 2)), zorder=1)
    ax.text(0, zs + 0.012, f"zero-shot CLIP = Tip-Adapter ≈ {zs:.2f}  (flat at every K)", fontsize=17, color=MUTED, va="bottom")
    out = {}
    for method, lab, col, ls in lines:
        s = d[d["method"] == method]
        s = s.set_index(s["K"].astype(str)).loc[ks]
        y, sd = s["macro_F1"].to_numpy(), s["macro_F1_sd_seeds"].fillna(0).to_numpy()
        out[method] = [round(v, 3) for v in y]
        ax.fill_between(x, y - sd, y + sd, color=col, alpha=0.16, lw=0, zorder=1)
        ax.plot(x, y, color=col, lw=3.2 if "founder" in method and "random" not in method else 2.4, ls=ls,
                marker="o", ms=8, mec="white", mew=1.5, zorder=3)
        dy = {"ours": 0.018, "raw": -0.016}.get(lab, 0)  # the two lines end close together
        ax.text(x[-1] + 0.14, y[-1] + dy, lab, va="center", fontsize=18, color=col if col != SAND else "#8A7650",
                fontweight="semibold" if lab == "ours" else "normal", linespacing=0.95)
    i16 = ks.index("16")
    a, b = out["linear_probe"][i16], out["linear_probe+founder"][i16]
    ax.annotate("", xy=(i16, b - 0.004), xytext=(i16, a + 0.004),
                arrowprops={"arrowstyle": "-|>", "color": TEAL_DEEP, "lw": 2.2, "mutation_scale": 22})
    ax.text(i16 - 0.12, (a + b) / 2, f"+{100 * (b - a):.1f}", ha="right", va="center", fontsize=21,
            fontweight="semibold", color=TEAL_DEEP)
    ax.set_xticks(x, ks)
    ax.set_xlim(-0.2, len(ks) - 1 + 1.25)
    ax.set_ylim(0.18, 0.66)
    ax.set_yticks([.2, .3, .4, .5, .6], [".20", ".30", ".40", ".50", ".60"])
    ax.tick_params(axis="y", colors=MUTED)
    ax.set_xlabel("labelled faces per class (K)", fontsize=18)
    ax.set_ylabel("macro-F1", fontsize=18)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0)
    ax.spines["bottom"].set_bounds(0, len(ks) - 1)
    fig.subplots_adjust(left=0.105, right=0.995, top=0.97, bottom=0.23)
    save(fig, "chart_kcurve")
    return out


def chart_kappa() -> dict:
    d = pd.read_csv(ROOT / "results" / "tables" / "human_vs_model.csv")
    d = d[(d["split"] == "test_random") & d["kappa_one_human"].notna()].set_index("rater")
    rows = [("Human vs human (Jan vs Cecilia)", "Human vs human", INK),
            ("Zero-shot CLIP vs a human (mean of Jan, Cecilia)", "Zero-shot CLIP", TEAL),
            ("EmoNet vs a human (mean of Jan, Cecilia)", "EmoNet", SAND),
            ("Combined model vs a human (mean of Jan, Cecilia)", "Combined model", TEAL_DEEP)]
    fig, ax = plt.subplots(figsize=(250 * MM, 92 * MM))
    hh = d.loc[rows[0][0]]
    ax.axvspan(hh.kappa_ci_low, hh.kappa_ci_high, color="#ECE6DA", zorder=0)
    ax.axvline(hh.kappa_one_human, color=INK, lw=1.2, ls=(0, (3, 3)), zorder=1)
    out = {}
    y = np.arange(len(rows))[::-1]
    for yi, (rater, lab, col) in zip(y, rows):
        r = d.loc[rater]
        out[lab] = [round(r.kappa_one_human, 2), round(r.kappa_ci_low, 2), round(r.kappa_ci_high, 2)]
        ax.plot([r.kappa_ci_low, r.kappa_ci_high], [yi, yi], color=col, lw=4, solid_capstyle="round", zorder=2)
        ax.scatter([r.kappa_one_human], [yi], s=340, color=col, edgecolor="white", lw=2.5, zorder=3)
        ax.text(r.kappa_one_human, yi + 0.27, f"{r.kappa_one_human:.2f}", va="bottom", ha="center",
                fontsize=20, fontweight="semibold", color=INK, zorder=4)
    ax.set_yticks(y, [lab for _, lab, _ in rows], fontsize=20)
    ax.set_xlim(0.15, 0.78)
    ax.set_ylim(-0.5, len(rows) - 0.15)
    ax.set_xlabel("Cohen's κ with one annotator  (0 = chance, 1 = perfect)", fontsize=18)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=1, zorder=0)
    fig.subplots_adjust(left=0.235, right=0.99, top=0.99, bottom=0.23)
    save(fig, "chart_kappa")
    return out


def chart_featuremap() -> dict:
    faces = pd.read_csv(ROOT / "annotations" / "four_class" / "support_pool.csv")
    founder = faces["founder_id"].to_numpy()
    feats, row_of = load_features("ViT-B-16", "face")
    rows_ = row_of[faces["face_id"]].to_numpy()
    top = faces["founder_id"].value_counts().index[:len(PERSON)]
    fig, axes = plt.subplots(1, 2, figsize=(250 * MM, 126 * MM), gridspec_kw={"wspace": 0.06})
    out = {}
    for ax, mode, title in zip(axes, ["none", "founder"], ["Raw CLIP features", "Founder's average removed"]):
        x = normalise_features(feats, row_of, mode)[rows_].astype(np.float64)
        xy, _ = pca_2d(x)
        nn, eta = nn_same(x, founder), eta_squared(x, founder)
        out[mode] = {"nn_same_person": round(nn, 3), "eta2_founder": round(eta, 3),
                     "eta2_expression": round(eta_squared(x, faces["label"].to_numpy()), 3)}
        is_top = np.isin(founder, top)
        ax.scatter(*xy[~is_top].T, s=26, c=OTHER, lw=0, zorder=1)
        for f, col in zip(top, PERSON):
            m = founder == f
            ax.scatter(*xy[m].T, s=70, c=col, lw=0.8, edgecolors="white", zorder=2)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True), s.set_color("#CFC8BA"), s.set_linewidth(1.2)
        ax.set_title(title, loc="left", fontsize=22, pad=8)
        lo, hi = xy[:, 1].min(), xy[:, 1].max()
        ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.text(0.03, 0.97, f"nearest face = same person: {nn:.0%}", transform=ax.transAxes,
                va="top", fontsize=19, fontweight="semibold", color=TEAL_DEEP if mode == "founder" else INK)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.91, bottom=0.01)
    save(fig, "chart_featuremap")
    return out


def chart_classes() -> dict:
    m = pd.read_csv(ROOT / "annotations" / "four_class" / "manifest.csv")
    m["set"] = np.where(m["split"] != "test", m["split"],
                        np.where(m["selection_group"] == "round1_random", "test (random)", "test (targeted)"))
    sets = ["support", "validation", "test (random)", "test (targeted)"]
    t = pd.crosstab(m["set"], m["label"]).loc[sets, list(EXPR)]
    founders = m.groupby("set")["founder_id"].nunique()
    fig, ax = plt.subplots(figsize=(250 * MM, 62 * MM))
    y = np.arange(len(sets))[::-1]
    for yi, s in zip(y, sets):
        left = 0
        for e, col in EXPR.items():
            n = t.loc[s, e]
            ax.barh(yi, n, left=left, height=0.66, color=col, edgecolor="white", lw=1.5)
            if n >= 45:
                ax.text(left + n / 2, yi, str(n), ha="center", va="center", fontsize=16, color=INK)
            left += n
        ax.text(left + 10, yi, f"{left:,} faces · {founders[s]} founders", va="center", fontsize=17, color=MUTED)
    ax.set_yticks(y, sets, fontsize=19)
    ax.set_xlim(0, 1130)
    ax.set_xticks([])
    ax.spines["left"].set_visible(False), ax.spines["bottom"].set_visible(False)
    fig.subplots_adjust(left=0.20, right=0.995, top=0.98, bottom=0.02)
    save(fig, "chart_classes")
    return {s: {**t.loc[s].astype(int).to_dict(), "founders": int(founders[s])} for s in sets}


def crop_img(path: str, name: str, size: int = 480) -> None:
    Image.open(ROOT / path).convert("RGB").resize((size, size), Image.LANCZOS).save(OUT / f"{name}.jpg", quality=92)


HERO = {"me_happy": "S06E04_393_t001918_f1", "me_surprised": "S06E04_393_t001943_f1",
        "other_happy": "S09E04_721_t001117_f1"}
# Beat CLIP: six Round-1 random-test faces, one story each (chosen by eye from all 163, see poster).
GAME = ["S05E03_274_t000337_f0", "S09E04_720_t000311_f0", "S04E03_170_t002397_f1",
        "S04E02_168_t001734_f0", "S07E01_499_t002078_f0", "S05E03_272_t000772_f0"]


def images_and_stats() -> dict:
    man = pd.read_csv(ROOT / "annotations" / "four_class" / "manifest.csv").set_index("face_id")
    # Hero: cosine of this example pair, and the average over all support + validation pairs.
    sv = man[man["split"].isin(["support", "validation"])].reset_index()
    feats, row_of = load_features("ViT-B-16", "face")
    e = feats[row_of[sv["face_id"]].to_numpy()].astype(np.float64)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    c = e @ e.T
    fo, la = sv["founder_id"].to_numpy(), sv["label"].to_numpy()
    same, sexp = fo[:, None] == fo[None], la[:, None] == la[None]
    iu = np.triu_indices(len(sv), 1)
    a = np.sort(c[iu][(same & ~sexp)[iu]])
    b = c[iu][(~same & sexp)[iu]]
    pos = {f: i for i, f in enumerate(sv["face_id"])}
    stats = {"cos_same_person_diff_expr_mean": round(float(a.mean()), 3),
             "cos_diff_person_same_expr_mean": round(float(b.mean()), 3),
             "p_same_person_closer": round(float(1 - np.searchsorted(a, b).sum() / (len(a) * len(b))), 4),
             "n_pairs": [int(len(a)), int(len(b))], "n_faces": len(sv),
             "example_me_happy_vs_me_surprised": round(float(c[pos[HERO["me_happy"]], pos[HERO["me_surprised"]]]), 3),
             "example_me_happy_vs_other_happy": round(float(c[pos[HERO["me_happy"]], pos[HERO["other_happy"]]]), 3)}
    for name, fid in HERO.items():
        crop_img(man.loc[fid, "path"], f"img_{name}")
    # Pixel illustration of the fix (as scripts/plot_identity_diagram.py): this founder's average face.
    crops = pd.read_parquet(ROOT / "data" / "crops" / "crops.parquet")
    quality = pd.read_parquet(ROOT / "data" / "faces" / "founder_faces.parquet")
    crops = crops.merge(quality[["face_id", "good_quality"]], on="face_id")
    labelled = set(pd.read_csv(ROOT / "annotations" / "expression_labels.csv").face_id)
    mine = crops[crops["founder_id"] == man.loc[HERO["me_happy"], "founder_id"]]
    unl = mine[~mine["face_id"].isin(labelled) & mine["good_quality"]]
    load = lambda p: np.asarray(Image.open(ROOT / p).convert("RGB").resize((480, 480), Image.LANCZOS), np.float32)  # noqa: E731
    mean = np.stack([load(p) for p in unl["path"]]).mean(0)
    Image.fromarray(mean.clip(0, 255).astype(np.uint8)).save(OUT / "img_mean.jpg", quality=92)
    for key in ["me_happy", "me_surprised"]:
        diff = (load(man.loc[HERO[key], "path"]) - mean).mean(axis=2)
        Image.fromarray(np.clip(128 + 2.0 * diff, 0, 255).astype(np.uint8)).save(OUT / f"img_diff_{key[3:]}.jpg", quality=92)
    stats["n_unlabelled_in_mean"] = int(len(unl))
    return stats


def game() -> list:
    from compare_labels import load as load_annotator
    from human_vs_model import MODELS, SIX_TO_FOUR, load_model
    man = pd.read_csv(ROOT / "annotations" / "four_class" / "manifest.csv").set_index("face_id")
    preds = {key: load_model(file, run) for key, _, file, run in MODELS}
    hum = {h: load_annotator(h, "1")["label"] for h in ["jan", "cecilia"]}
    out = []
    for i, fid in enumerate(GAME, 1):
        crop_img(man.loc[fid, "path"], f"game_{i}", 400)
        a, b = (SIX_TO_FOUR[hum[h][fid]] for h in ["jan", "cecilia"])
        out.append({"n": i, "face_id": fid, "answer": man.loc[fid, "label"], "annotators_agree": bool(a == b),
                    "annotator_labels": sorted({a, b}), "talking": int(man.loc[fid, "talking"]),
                    **{k: preds[k][fid] for k in preds}})
    return out


def talking() -> dict:
    """Neutral test faces called 'surprised', split by whether the founder is talking."""
    from human_vs_model import MODELS, load_model
    from predictions import load_faces
    preds = {key: load_model(file, run) for key, _, file, run in MODELS[:2]}  # zero-shot, EmoNet
    out = {}
    for split in ["test_random", "test_targeted"]:
        f = load_faces(split)
        f = f[f["label"] == "neutral"]
        for t, name in [(1, "talking"), (0, "silent")]:
            s = f[f["talking"] == t]
            out[f"{split}|{name}"] = {"n": len(s), **{k: round(float((s["face_id"].map(p) == "surprised").mean()), 3)
                                                     for k, p in preds.items()}}
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    numbers = {"results": chart_results(), "leakage": chart_leakage(), "kappa": chart_kappa(),
               "kcurve": chart_kcurve(),
               "featuremap": chart_featuremap(), "classes": chart_classes(), "hero": images_and_stats(),
               "talking": talking()}
    g = game()
    (OUT / "game.json").write_text(json.dumps(g, indent=1))
    (OUT / "stats.json").write_text(json.dumps(numbers, indent=1))
    print(json.dumps(numbers, indent=1))
    for r in g:
        print(r)


if __name__ == "__main__":
    main()
