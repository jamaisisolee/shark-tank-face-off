"""Draw the pipeline figure for the paper (full text width, CVPR `figure*`).

Writes figures/pipeline.pdf (vector, for LaTeX) and figures/pipeline.png (preview).
Counts come from EXECUTION_PLAN.md (status table, Gate A) and labels-v1; update COUNTS
if the data changes.

    uv run python scripts/pipeline_figure.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COUNTS = {
    "episodes": 14,
    "pitches": 56,
    "frames": "29,914",
    "shots": "13,935",
    "faces": "46,051",
    "founders": 90,
    "founder_fix": "6/128 (4.7%)",
    "crops": "16,792",
    "labels6": "2,088",
    "labels4": "2,054",
    "support": 748,
    "val": 500,
    "test_random": 186,
    "test_targeted": 620,
}

# Print-safe fills; one accent marks our contribution.
DATA_FILL = "#eef0f3"
MODEL_FILL = "#e3eefa"
ANALYSIS_FILL = "#fbeedd"
EDGE = "#4a4f57"
ACCENT = "#c2410c"
TEXT = "#1f2328"

W, H = 7.0, 2.45  # inches; CVPR text width is ~6.9 in
GAP = 0.18
TITLE_SIZE = 7.2
BODY_SIZE = 6.0


def box(ax, x, y, w, h, title, body, fill, edge=EDGE, lw=0.8):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc=fill, ec=edge, lw=lw,
        )
    )
    ax.text(x + w / 2, y + h - 0.1, title, ha="center", va="top",
            fontsize=TITLE_SIZE, fontweight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 0.27, body, ha="center", va="top",
            fontsize=BODY_SIZE, color=TEXT, linespacing=1.3)
    return (x, y, w, h)


def arrow(ax, x0, y0, x1, y1, label=None):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color=EDGE,
                                 shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, max(y0, y1) + 0.06, label, ha="center",
                va="bottom", fontsize=BODY_SIZE - 0.6, style="italic", color=EDGE)


def chain(ax, boxes, labels=None):
    labels = labels or [None] * (len(boxes) - 1)
    for (a, b, lab) in zip(boxes, boxes[1:], labels):
        ya = a[1] + a[3] / 2
        arrow(ax, a[0] + a[2], ya, b[0], ya, lab)


def main():
    c = COUNTS
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Row 1: data pipeline.
    y1, h1, w1, x = 1.37, 1.0, 1.0, 0.05
    row1 = []
    for title, body in [
        ("Episodes", f"{c['episodes']} episodes\n{c['pitches']} pitches\nboundaries annotated"),
        ("Frames", f"{c['frames']} frames\n(1 per second)\n{c['shots']} shots"),
        ("Faces", f"{c['faces']} faces\nInsightFace\n(SCRFD + ArcFace)"),
        ("Founders", f"Sharks removed\n{c['founders']} founders\nreview fixed\n{c['founder_fix']}"),
        ("Crops", f"{c['crops']} faces\nface view (1.5×)\nwide view (3×)"),
        ("Labels", f"{c['labels4']} four-class\nsupport {c['support']}\nval {c['val']}\n"
                   f"test {c['test_random']} random\n+ {c['test_targeted']} targeted"),
    ]:
        row1.append(box(ax, x, y1, w1, h1, title, body, DATA_FILL))
        x += w1 + GAP
    chain(ax, row1)

    # Row 2: models and analysis.
    y2, h2 = 0.08, 1.0
    widths = [1.0, 1.7, 1.1, 1.2, 1.04]
    gaps = [GAP, GAP, 0.38, GAP]  # wider gap leaves room for the "frozen model" label
    xs = [0.02]
    for w, g in zip(widths[:-1], gaps):
        xs.append(xs[-1] + w + g)

    feats = box(ax, xs[0], y2, widths[0], h2, "Features",
                "CLIP RN50,\nViT-B/16\nface & wide view", MODEL_FILL)
    models = box(ax, xs[1], y2, widths[1], h2, "Classifiers",
                 "zero-shot CLIP · EmoNet\nTip-Adapter (K = 1…32, all)\nlinear probe",
                 MODEL_FILL)
    # Our extension, inside the classifier box.
    ex_w, ex_h = widths[1] - 0.1, 0.24
    ex_x, ex_y = xs[1] + 0.05, y2 + 0.07
    ax.add_patch(FancyBboxPatch((ex_x, ex_y), ex_w, ex_h,
                                boxstyle="round,pad=0,rounding_size=0.04",
                                fc="white", ec=ACCENT, lw=1.0))
    ax.text(ex_x + ex_w / 2, ex_y + ex_h / 2, "+ identity normalisation (ours)",
            ha="center", va="center", fontsize=BODY_SIZE, fontweight="bold", color=ACCENT)

    rq1 = box(ax, xs[2], y2, widths[2], h2, "RQ1: expression",
              "unseen founders\nmacro-F1\nfounder-bootstrap CI", ANALYSIS_FILL)
    agg = box(ax, xs[3], y2, widths[3], h2, "Aggregate",
              "presentation + Q&A\nface → shot →\nfounder → pitch", ANALYSIS_FILL)
    rq2 = box(ax, xs[4], y2, widths[4], h2, "RQ2: funding",
              f"M0 / M1 / M2\nn = {c['pitches']} pitches\n(exploratory)", ANALYSIS_FILL)
    chain(ax, [feats, models, rq1, agg, rq2], [None, None, "frozen\nmodel", None])

    # Snake connector: Labels (end of row 1) → Features (start of row 2).
    lab = row1[-1]
    x_start, y_mid = lab[0] + lab[2] / 2, (y1 + y2 + h2) / 2
    x_end = feats[0] + feats[2] / 2
    ax.plot([x_start, x_start, x_end], [y1, y_mid, y_mid], color=EDGE, lw=0.8,
            solid_joinstyle="round")
    arrow(ax, x_end, y_mid, x_end, y2 + h2)

    out = Path("figures")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "pipeline.pdf")
    fig.savefig(out / "pipeline.png", dpi=300)
    print(f"wrote {out / 'pipeline.pdf'} and {out / 'pipeline.png'}")


if __name__ == "__main__":
    main()
