"""Export the data behind the interactive 3D slide (presentation/faceoff.html).

For every labelled support and test face (CLIP ViT-B/16, face crop) and each identity
normalisation mode (none | founder | global | random, see identity_norm.py) this writes:
  - a 3D t-SNE layout (cosine distance), Procrustes-rotated onto the "none" layout so the
    slide can morph between modes without spinning;
  - for each test face, its 8 nearest support faces in the full 512-D space (the faces
    Tip-Adapter's memory would retrieve);
  - summary numbers computed in 512-D on the test faces: how often the nearest neighbour is the
    same founder, and how many founders / how many matching expressions sit behind the 16
    nearest memories.
Only coordinates, labels and anonymous founder numbers are written: no images, no names.

The "example" face on the slide was picked by hand to show the effect clearly (a surprised face
whose 8 nearest memories are all the wrong expression from 2 founders); the slide also shows the
averages over all test faces, which are the numbers to quote.

Also rebuilds presentation/faceoff_standalone.html: the slide page with this data inlined, so it
opens by double-click without a local server (fonts and three.js still load from the internet).

    uv run --with scikit-learn scripts/export_deck_embedding.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from identity_norm import NORM_MODES, normalise_features

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features" / "clip_ViT-B-16_face.npy"
INDEX = ROOT / "data" / "features" / "clip_ViT-B-16_face_index.csv"
MANIFEST = ROOT / "annotations" / "four_class" / "manifest.csv"
OUT_DIR = ROOT / "presentation"
LABELS = ["neutral", "happy", "surprised", "negative"]
EXAMPLE_TEST_ROW = 83  # position in test order of the hand-picked example face (see docstring)


def export(seed: int = 0) -> dict:
    feats = np.load(FEATURES)
    idx = pd.read_csv(INDEX)
    row_of = pd.Series(idx["row"].to_numpy(), index=idx["face_id"])
    man = pd.read_csv(MANIFEST)
    man = man[man["face_id"].isin(row_of.index)]
    df = man[man["split"].isin(["support", "test"])].reset_index(drop=True)

    label = np.array([LABELS.index(x) for x in df["label"].astype(str)])
    founders = sorted(set(df["founder_id"].astype(str)))
    founder = np.array([founders.index(x) for x in df["founder_id"].astype(str)])
    is_test = (df["split"] == "test").to_numpy()
    support_rows = np.where(~is_test)[0]

    out = {"labels": LABELS, "n": len(df), "split": is_test.astype(int).tolist(),
           "label": label.tolist(), "founder": founder.tolist(),
           "talking": df["talking"].fillna(0).astype(int).tolist(),
           "pos": {}, "nbr": {}, "stats": {}}
    ref = None
    for mode in NORM_MODES:
        x = normalise_features(feats, row_of, mode, seed=seed)[row_of[df["face_id"]].to_numpy()]

        # 512-D numbers on test faces
        t = x[is_test]
        sim = t @ t.T
        np.fill_diagonal(sim, -9)   # a face must not be its own nearest neighbour
        nn = sim.argmax(1)
        ft, lt = founder[is_test], label[is_test]
        # The 16 most similar support faces per test face: what Tip-Adapter's memory would retrieve.
        top = support_rows[np.argsort(-(t @ x[~is_test].T), axis=1)[:, :16]]
        out["stats"][mode] = {
            "nn_same_founder": round(float((ft[nn] == ft).mean()), 3),
            "nn_same_label": round(float((lt[nn] == lt).mean()), 3),
            "mem16_same_label": round(float((label[top] == lt[:, None]).mean()), 3),
            "mem16_distinct_founders": round(float(np.mean([len(set(founder[r])) for r in top])), 2),
        }
        out["nbr"][mode] = top[:, :8].tolist()

        # 3D layout
        y = TSNE(3, metric="cosine", perplexity=30, init="pca", random_state=seed,
                 max_iter=1500).fit_transform(x)
        # Centre and scale the layout so 95% of points lie inside the unit sphere.
        y -= y.mean(0)
        y /= np.percentile(np.linalg.norm(y, axis=1), 95)
        if ref is None:
            ref = y
        else:
            # Rotate onto the first ("none") layout, so the slide morphs between modes without spinning.
            rot, _ = orthogonal_procrustes(y, ref)
            y = y @ rot
        out["stats"][mode]["sil_founder_3d"] = round(float(silhouette_score(y[is_test], ft)), 3)
        out["pos"][mode] = np.round(y, 3).flatten().tolist()
        print(mode, out["stats"][mode], flush=True)

    out["test_index"] = np.where(is_test)[0].tolist()
    out["example"] = out["test_index"][EXAMPLE_TEST_ROW]
    return out


def build_standalone(data: dict) -> Path:
    page = (OUT_DIR / "faceoff.html").read_text()
    # Inline the data into the page, so the standalone file opens by double-click (no server).
    blob = json.dumps(data, separators=(",", ":"))
    html = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n'
            '<style>body{margin:0}[hidden]{display:none!important}</style>\n'
            f"<script>window.EMB={blob};</script>\n</head><body>\n{page}\n</body></html>\n")
    path = OUT_DIR / "faceoff_standalone.html"
    path.write_text(html)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    data = export(args.seed)
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / "emb.json").write_text(json.dumps(data, separators=(",", ":")))
    print("wrote presentation/emb.json")
    print("wrote", build_standalone(data).relative_to(ROOT))


if __name__ == "__main__":
    main()
