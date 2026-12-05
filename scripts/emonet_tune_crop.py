"""Choose EmoNet's crop size using VALIDATION faces only (task B5).

Our crops are 1.5x the face detector box. CROP_SCALE says how much of the crop EmoNet sees:
    1.5  -> only the centre 1/1.5 (= the tight detector box; what the plan assumed)
    1.0  -> the whole crop (closest to EmoNet's own training window, ~1.8x its landmark box)
We try several values and compare validation macro-F1. Test faces are never touched.
Re-run after the Round 2+ labels are frozen (validation will have many more rare-class faces).

Usage (from the repository root):
    uv run scripts/emonet_tune_crop.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so we can import our own scripts
import emonet_predict as ep  # noqa: E402
from emonet_map import OUR_CLASSES, VALIDATION, map_to_four  # noqa: E402

SCALES = [1.0, 1.1, 1.2, 1.35, 1.5]


def f1_per_class(true: pd.Series, pred: pd.Series) -> dict[str, float]:
    """F1 for each of our 4 classes (harmonic mean of precision and recall)."""
    out = {}
    for c in OUR_CLASSES:
        tp = ((true == c) & (pred == c)).sum()
        prec = tp / (pred == c).sum() if (pred == c).sum() else 0.0
        rec = tp / (true == c).sum() if (true == c).sum() else 0.0
        out[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return out


def main() -> None:
    # Validation faces with two-annotator (adjudicated) labels whose crop is on this laptop.
    val = pd.read_csv(VALIDATION)
    val = val[val["label_source"] == "adjudicated"]
    val = val[val["path"].apply(lambda p: (ep.ROOT / p).exists())].reset_index(drop=True)
    print(f"{len(val)} validation faces from {val['founder_id'].nunique()} founders")
    print(val["label"].value_counts().to_string(), "\n")

    device = ep.pick_device()
    net = ep.load_model(device)
    paths = [ep.ROOT / p for p in val["path"]]
    rows = []
    for scale in SCALES:
        probs = []
        with torch.no_grad():
            for i in range(0, len(paths), 16):
                x = torch.stack([ep.prepare(p, scale) for p in paths[i : i + 16]]).to(device)
                probs.append(torch.softmax(net(x)["expression"], dim=1).cpu().numpy())   # 8-class probabilities
        pred8 = pd.DataFrame(np.concatenate(probs), columns=[f"p_{c}" for c in ep.CLASSES])
        pred8["face_id"] = val["face_id"]
        pred = map_to_four(pred8)["pred"]   # EmoNet's 8 classes -> our 4 (mapping fixed in advance)

        f1 = f1_per_class(val["label"], pred)
        rows.append(
            {
                "crop_scale": scale,
                "accuracy": (val["label"] == pred).mean(),
                "macro_F1": sum(f1.values()) / len(f1),
                **{f"F1_{c}": v for c, v in f1.items()},
            }
        )
        print(f"  crop_scale {scale}: done")

    res = pd.DataFrame(rows)
    print("\n" + res.round(3).to_string(index=False))
    out = ep.ROOT / "data" / "predictions" / "emonet_crop_scale_validation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)
    best = res.loc[res["macro_F1"].idxmax(), "crop_scale"]
    print(f"\nBEST_SCALE={best}  (highest validation macro-F1; saved table to {out.relative_to(ep.ROOT)})")


if __name__ == "__main__":
    main()