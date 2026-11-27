"""Feature-space picture (B2.6): who vs what in CLIP's face features, before and after removing identity.

Descriptive only: the 748 labelled support faces, test never used, nothing is selected here.
Each row is one feature version, projected to 2D with its own PCA (plain numpy SVD, fitted on
these support faces), so the two axes are the two largest sources of variation in that version:
  1. raw CLIP ViT-B/16 face features;
  2. founder mean (the GATE extension): each face minus its founder's mean unlabelled face;
  3. identity directions (Phase 4, B2.14): the 44 between-founder directions removed (k = 44, the
     setting that removes most identity while keeping expression, see identity_diagnostic.md).
Left column: the six founders with the most labelled support faces in colour (letters A-F, not
their IDs), all others grey.
Right column: the same points coloured by expression.

Each panel also states two numbers computed in the full 512-D space on these support faces, so the
picture is never the evidence on its own: the share of faces whose nearest other face is the same
person, and the share of variance explained by founder / by expression (eta squared, as in
identity_diagnostic.py). A 2D projection keeps only part of the variance (shown on the axes).

    uv run python scripts/plot_feature_map.py

Writes figures/feature_map.{pdf,png} and results/tables/feature_map.{csv,md}.
"""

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
from identity_norm import normalise_features, project_features  # noqa: E402
from phase4_memory import BACKBONE, VIEW  # noqa: E402
from predictions import ROOT, to_md  # noqa: E402

FIG = ROOT / "figures" / "feature_map"
RES = ROOT / "results" / "tables"
N_HIGHLIGHT = 6
FOUNDER_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
OTHER = "#d0cfca"
EXPRESSIONS = [("neutral", "#b4b3ad"), ("happy", "#eb6834"), ("surprised", "#2a78d6"),
               ("negative", "#1baf7a")]
INK, MUTED = "#0b0b0b", "#52514e"


def versions(feats, row_of):
    return [("Raw CLIP features", normalise_features(feats, row_of, "none")),
            ("Founder mean removed (GATE)", normalise_features(feats, row_of, "founder")),
            ("Identity directions removed (k = 44)", project_features(feats, row_of, "subspace", 44, False)[0])]


def pca_2d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xc = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:2].T, (s**2 / (s**2).sum())[:2]


def nn_same(x: np.ndarray, groups: np.ndarray) -> float:
    c = x @ x.T
    np.fill_diagonal(c, -np.inf)
    return float(np.mean(groups[c.argmax(axis=1)] == groups))


def main() -> None:
    faces = pd.read_csv(ROOT / "annotations" / "four_class" / "support_pool.csv")
    founder, label = faces["founder_id"].to_numpy(), faces["label"].to_numpy()
    feats, row_of = load_features(BACKBONE, VIEW)
    rows_ = row_of[faces["face_id"]].to_numpy()
    top = faces["founder_id"].value_counts().index[:N_HIGHLIGHT]

    plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(3, 2, figsize=(6.9, 9.0))
    stats = []
    for (name, F), axrow in zip(versions(feats, row_of), axes):
        x = F[rows_].astype(np.float64)
        xy, var = pca_2d(x)
        s = {"features": name, "n_faces": len(x), "n_founders": len(set(founder)),
             "nn_same_person": nn_same(x, founder), "nn_same_expression": nn_same(x, label),
             "eta2_founder": eta_squared(x, founder), "eta2_expression": eta_squared(x, label),
             "pc1_var": var[0], "pc2_var": var[1]}
        stats.append(s)
        ax_f, ax_e = axrow
        is_top = np.isin(founder, top)
        ax_f.scatter(*xy[~is_top].T, s=5, c=OTHER, lw=0, label=f"other {len(set(founder)) - N_HIGHLIGHT} founders", zorder=1)
        for letter, f, col in zip("ABCDEF", top, FOUNDER_COLOURS):
            m = founder == f
            ax_f.scatter(*xy[m].T, s=9, c=col, lw=0.3, edgecolors="white", zorder=2,
                         label=f"founder {letter} ({m.sum()})")
        for e, col in EXPRESSIONS:
            m = label == e
            ax_e.scatter(*xy[m].T, s=6 if e == "neutral" else 9, c=col, lw=0.3, edgecolors="white",
                         zorder=1 if e == "neutral" else 2, label=f"{e} ({m.sum()})")
        notes = [f"same person as nearest face: {s['nn_same_person']:.0%}\n"
                 f"variance explained by founder: {s['eta2_founder']:.0%}",
                 f"same expression as nearest face: {s['nn_same_expression']:.0%}\n"
                 f"variance explained by expression: {s['eta2_expression']:.1%}"]
        lo, hi = xy[:, 1].min(), xy[:, 1].max()
        for ax, note, colour_by in zip(axrow, notes, ["founder", "expression"]):
            ax.set_ylim(lo - 0.04 * (hi - lo), hi + 0.30 * (hi - lo))  # room for the numbers
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlabel(f"PC1 ({var[0]:.0%} of variance)")
            ax.set_ylabel(f"PC2 ({var[1]:.0%})")
            ax.set_title(f"{name}, coloured by {colour_by}", fontsize=8, loc="left", color=INK)
            ax.text(0.02, 0.98, note, transform=ax.transAxes, va="top", ha="left", fontsize=6.8,
                    color=INK, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    for ax, ncol in [(axes[0, 0], 4), (axes[0, 1], 2)]:  # both two rows, so the panels line up
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=ncol, frameon=False,
                  fontsize=6.5, markerscale=1.6, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(h_pad=1.6)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")

    d = pd.DataFrame(stats)
    RES.mkdir(parents=True, exist_ok=True)
    d.to_csv(RES / "feature_map.csv", index=False)
    show = d.assign(**{c: (100 * d[c]).round(1) for c in d.columns if c not in ("features", "n_faces", "n_founders")})
    (RES / "feature_map.md").write_text(
        "# Feature map (B2.6): numbers behind figures/feature_map\n\n"
        f"{BACKBONE} {VIEW}, {len(faces)} labelled support faces, {faces['founder_id'].nunique()} founders; "
        "test never used. All in %, computed in the full 512-D space (nearest = nearest other support "
        "face by cosine); pc1/pc2 = share of variance kept by the 2D picture.\n\n" + to_md(show) + "\n")
    print(to_md(show))
    print(f"wrote {FIG}.pdf/.png and {RES}/feature_map.{{csv,md}}")


if __name__ == "__main__":
    main()
