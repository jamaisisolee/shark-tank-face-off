"""Row-normalised confusion matrices (B2.4): zero-shot CLIP vs EmoNet vs the combined model.

Analysis of existing Phase 3 test results only (no new choices, nothing re-scored):
  eval/headline/test_{random,targeted}/confusion.csv   (written by evaluate.py)

Each cell shows the share of the true class (row) given each prediction (column), with the raw
count underneath, so rows sum to 1. EmoNet is the *raw* EmoNet run (no calibration): it is the
run behind the paper's "talking is mistaken for surprise" finding (28 of 87 neutral faces called
surprised on the random test). The calibrated variant stays in the main results table.

    uv run python scripts/plot_confusion.py

Writes figures/confusion_test_random.{pdf,png} and figures/confusion_test_targeted.{pdf,png}.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictions import ROOT  # noqa: E402

EVAL = ROOT / "eval" / "headline"
FIG = ROOT / "figures"
CLASSES = ["neutral", "happy", "surprised", "negative"]
SPLITS = {"test_random": "Random test", "test_targeted": "Targeted test"}
RUNS = [  # (run name in confusion.csv, panel title)
    ("zeroshot ViT-B-16 face K=0", "Zero-shot CLIP ViT-B/16"),
    ("emonet", "EmoNet"),
    ("fusion[stack+bias]:probe + zs:ViT-B-16/face/none + emonet/none ViT-B-16 face K=all",
     "Combined model"),
]
INK, MUTED = "#0b0b0b", "#52514e"


def load(split: str) -> dict[str, np.ndarray]:
    """Return {run: 4x4 count matrix} with rows = true class, columns = predicted class."""
    d = pd.read_csv(EVAL / split / "confusion.csv")
    out = {}
    for run, _ in RUNS:
        r = d[d.run == run].set_index("true")
        assert len(r) == len(CLASSES), (split, run, len(r))
        out[run] = r.loc[CLASSES, [f"pred_{c}" for c in CLASSES]].to_numpy()
    sizes = {int(m.sum()) for m in out.values()}
    assert len(sizes) == 1, f"runs in {split} are scored on different face sets: {sizes}"
    return out


def macro_f1(split: str) -> dict[str, float]:
    """Headline macro-F1 per run, read from evaluate.py's metrics.csv (same numbers as the paper)."""
    d = pd.read_csv(EVAL / split / "metrics.csv").set_index("run")
    return {run: float(d.loc[run, "macro_F1"]) for run, _ in RUNS}


def plot(split: str) -> None:
    mats = load(split)
    f1 = macro_f1(split)
    n = next(iter(mats.values())).sum(1).astype(int)  # faces per true class (same for every run)
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.55), sharey=True)
    for ax, (run, title) in zip(axes, RUNS):
        m = mats[run]
        norm = m / m.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(m[i, j])})", ha="center", va="center",
                        fontsize=6.5, linespacing=1.1,
                        color="white" if norm[i, j] > 0.55 else INK)
        ax.set_title(f"{title}\nmacro-F1 {f1[run]:.3f}", fontsize=8, loc="left")
        ax.set_xticks(range(4), CLASSES, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_xlabel("Predicted")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(4), [f"{c} ({k})" for c, k in zip(CLASSES, n)])
    axes[0].set_ylabel("True (faces)")
    fig.tight_layout(w_pad=0.6)
    for ext in ["pdf", "png"]:
        fig.savefig(FIG / f"confusion_{split}.{ext}", dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/confusion_{split}.pdf/.png  ({SPLITS[split]}, {n.sum()} faces)")


def main() -> None:
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK})
    FIG.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        plot(split)


if __name__ == "__main__":
    main()
