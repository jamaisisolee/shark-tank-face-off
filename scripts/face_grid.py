"""Face grid for the paper: faces with the true label and each model's prediction.

Picks faces from one evaluation set, balanced over the four classes, and shows each
model's guess marked ✓ (right) or ✗ (wrong). For runs with several seeds
(Tip-Adapter, linear probe) the first seed is shown, so each prediction is a real
model output, not a vote.

    uv run python scripts/face_grid.py --split test_random <prediction files>
    uv run python scripts/face_grid.py --split test_random --pick failures --n 10 <files>
    uv run python scripts/face_grid.py --faces S04E03_170_t002372_f1,... <files>

--pick mixed     (default) per class: one face every model gets right, the rest
                 faces where the models disagree
--pick failures  faces most models get wrong
--pick hits      faces every model gets right

Writes figures/face_grid_<split>_<pick>.pdf and .png. Paper: publish only the figure,
never the crops themselves.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from predictions import CLASSES, ROOT, RUN_KEYS, SPLITS, load_faces, load_predictions

# Short names so each line fits a tile; spell them out in the figure caption.
NAMES = {
    "zeroshot": "Zero-shot",
    "tip_adapter": "Tip",
    "tip_adapter_idnorm": "Tip+ID",
    "tip_adapter+founder": "Tip+ID",
    "linear_probe": "Probe",
    "emonet": "EmoNet",
}
RIGHT, WRONG, INK = "#1a7f37", "#cf222e", "#1f2328"
COLS = 5


def short_names(runs):
    """Display name per run; add K or view only when a method appears twice."""
    names = {}
    for r in runs:
        base = ("Fusion" if r["method"].startswith("fusion[")
                else NAMES.get(r["method"], r["method"]))
        twins = [o for o in runs if o["method"] == r["method"]]
        if len(twins) > 1:
            extra = [f"K={r['K']}" if len({o["K"] for o in twins}) > 1 else "",
                     r["view"] if len({o["view"] for o in twins}) > 1 else ""]
            base += " (" + ", ".join(e for e in extra if e) + ")"
        names[tuple(r[k] for k in RUN_KEYS)] = base
    return names


def pick_faces(table, n, pick, rng):
    """table: one row per face, `label` + one column per run with its prediction."""
    runs = [c for c in table.columns if c not in ("face_id", "label")]
    n_right = sum((table[r] == table["label"]).astype(int) for r in runs)
    table = table.assign(n_right=n_right)
    # A ranked candidate queue per class, then take one per class in turn, so the
    # classes stay balanced (10 faces → 3, 3, 2, 2) and a short class is topped up by others.
    queues = {}
    for c in CLASSES:
        t = table[table["label"] == c].sample(frac=1, random_state=rng)
        if pick == "hits":
            q = t[t["n_right"] == len(runs)]["face_id"]
        elif pick == "failures":
            q = t.sort_values("n_right", kind="stable")["face_id"]
        else:  # mixed: one face every model gets right, then faces the models disagree on
            hit = t[t["n_right"] == len(runs)]["face_id"][:1]
            split = t[(t["n_right"] > 0) & (t["n_right"] < len(runs))]["face_id"]
            rest = t[~t["face_id"].isin(hit) & ~t["face_id"].isin(split)]["face_id"]
            q = list(hit) + list(split) + list(rest)
        queues[c] = list(q)
    chosen = []
    while len(chosen) < n and any(queues.values()):
        for c in CLASSES:
            if queues[c] and len(chosen) < n:
                chosen.append(queues[c].pop(0))
    # Show faces grouped by class.
    return sorted(chosen, key=lambda f: CLASSES.index(table.set_index("face_id").loc[f, "label"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", nargs="+", type=Path, help="prediction CSV files")
    ap.add_argument("--split", default="test_random", choices=list(SPLITS))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--pick", default="mixed", choices=["mixed", "failures", "hits"])
    ap.add_argument("--faces", default=None, help="comma-separated face_ids instead of --pick")
    ap.add_argument("--view", default="face", choices=["face", "wide"], help="which crop to show")
    ap.add_argument("--seed", type=int, default=0, help="random seed for picking faces")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    faces = load_faces(args.split).set_index("face_id")
    preds = load_predictions(args.pred)
    preds = preds[preds["face_id"].isin(faces.index)]
    # First seed of every run.
    first = preds.groupby(RUN_KEYS)["seed"].transform("min")
    preds = preds[preds["seed"] == first]
    runs = preds[RUN_KEYS].drop_duplicates().to_dict("records")
    names = short_names(runs)
    preds["run"] = [names[k] for k in zip(*(preds[c] for c in RUN_KEYS))]
    table = preds.pivot(index="face_id", columns="run", values="pred")[list(names.values())]
    table = table.dropna().join(faces["label"]).reset_index()

    if args.faces:
        chosen = args.faces.split(",")
        unknown = set(chosen) - set(table["face_id"])
        if unknown:
            raise SystemExit(f"not in {args.split} or missing predictions: {sorted(unknown)}")
    else:
        chosen = pick_faces(table, args.n, args.pick, np.random.RandomState(args.seed))
    table = table.set_index("face_id")

    # Layout in inches: image, then one text line for the truth and one per model.
    rows = int(np.ceil(len(chosen) / COLS))
    img, gap, line_h, pad = 1.3, 0.08, 0.12, 0.14
    text_h = (1 + len(names)) * line_h
    cell_h = img + text_h + pad
    W, H = COLS * img + (COLS + 1) * gap, rows * cell_h + gap
    fig = plt.figure(figsize=(W, H))
    axes = []
    for k in range(len(chosen)):
        r, c = divmod(k, COLS)
        x0 = gap + c * (img + gap)
        y0 = H - gap - r * cell_h - img
        ax = fig.add_axes([x0 / W, y0 / H, img / W, img / H])
        ax.axis("off")
        axes.append(ax)
    for ax, fid in zip(axes, chosen):
        path = ROOT / faces.loc[fid, "path"]
        if args.view == "wide":
            path = Path(str(path).replace("/crops/", "/crops_wide/"))
        ax.imshow(Image.open(path), aspect="auto")
        true = table.loc[fid, "label"]
        ax.text(0.5, -0.03, f"True: {true}", transform=ax.transAxes, ha="center", va="top",
                fontsize=7, fontweight="bold", color=INK)
        for i, name in enumerate(names.values()):
            p = table.loc[fid, name]
            ok = p == true
            ax.text(0.5, -0.03 - (i + 1) * line_h / img, f"{name}: {p} {'✓' if ok else '✗'}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=6,
                    color=RIGHT if ok else WRONG)

    tag = "chosen" if args.faces else args.pick
    out = args.out or ROOT / "figures" / f"face_grid_{args.split}_{tag}"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"wrote {out.with_suffix('.pdf')} and .png")
    print("faces:", ",".join(chosen))


if __name__ == "__main__":
    main()
