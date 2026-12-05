"""Prepare temporary fear-candidate contact sheets for positive-only review.

No non-fear annotations are written to the repository. Candidate index and
contact sheets live under /private/tmp and can be discarded after review.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent.parent
OUT = Path("/private/tmp/cv_fear_only_review")
SAMPLES = ["label_round1.csv", "label_round2.csv", "label_rare1.csv",
           "label_rare2.csv", "label_fear1.csv", "label_sad1.csv"]
NEAR = {"test": 14, "validation": 5, "support": 5}
MODEL = {"test": 146, "validation": 35, "support": 35}


def main() -> None:
    if (OUT / "candidates.csv").exists():
        raise SystemExit(f"{OUT}/candidates.csv exists; refusing to overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    ff = pd.read_parquet(ROOT / "data/faces/founder_faces.parquet")
    crops = pd.read_parquet(ROOT / "data/crops/crops.parquet")[["face_id", "path"]]
    splits = pd.read_csv(ROOT / "annotations/splits.csv")[["dataset_pitch_number", "split"]]
    d = ff.loc[ff.good_quality].merge(crops, on="face_id", validate="one_to_one")
    d = d.merge(splits, on="dataset_pitch_number")
    for name, path in (("b2", "enet_b2_8_scores.parquet"),
                       ("afew", "enet_b0_8_best_afew_scores.parquet")):
        scores = pd.read_parquet(ROOT / "data/faces" / path)[["face_id", "fear"]]
        d = d.merge(scores.rename(columns={"fear": "fear_" + name}),
                    on="face_id", validate="one_to_one")
    d["shot_key"] = d.dataset_pitch_number.astype(str) + ":" + d.shot_id.astype(str)
    previous = pd.concat([pd.read_csv(ROOT / "annotations" / name)
                          for name in SAMPLES], ignore_index=True)
    prior = d[d.face_id.isin(previous.face_id)]
    if len(prior) != len(previous):
        raise SystemExit("Previous sample missing from score table")
    # Never reuse a camera shot already used by an earlier sample (its frames are near-duplicates).
    used = set(prior.shot_key)
    d = d[~d.shot_key.isin(used)].copy()
    r1 = pd.read_csv(ROOT / "annotations/expression_labels.csv")[["face_id", "label"]]
    jan = pd.read_csv(ROOT / "annotations/labels/jan.csv", dtype={"round": str})
    known = pd.concat([r1, jan[jan["round"] != "1"][["face_id", "label"]]])
    known = known[known.label == "fear"].merge(
        ff[["face_id", "founder_id", "t_episode"]], on="face_id")
    # Seconds to the same founder's nearest face already labelled fear: expressions cluster in time.
    d["nearest_fear_sec"] = np.inf
    for founder, group in known.groupby("founder_id"):
        mask = d.founder_id == founder
        if mask.any():
            t = d.loc[mask, "t_episode"].to_numpy()
            d.loc[mask, "nearest_fear_sec"] = np.abs(
                t[:, None] - group.t_episode.to_numpy()[None, :]).min(axis=1)
    d["fear_rank"] = (d.fear_b2 + d.fear_afew) / 2
    d.loc[d.window == "qa", "fear_rank"] *= 1.10
    picks = []
    founder_count = Counter()
    near_count = Counter()

    def take(pool: pd.DataFrame, n: int, source: str) -> None:
        count = 0
        for row in pool.itertuples():
            if count == n:
                break
            # At most one face per shot and 8 per founder (fewer for "near" picks).
            if row.shot_key in used or founder_count[row.founder_id] >= 8:
                continue
            if source == "near" and near_count[row.founder_id] >= 2:
                continue
            used.add(row.shot_key)
            founder_count[row.founder_id] += 1
            if source == "near":
                near_count[row.founder_id] += 1
            picks.append(row)
            count += 1
        if count != n:
            raise SystemExit(f"Only {count}/{n} eligible for {source}")

    # "near": faces within 30 s of a known fear face of the same founder, closest first.
    for split, n in NEAR.items():
        pool = d[(d.split == split) & (d.nearest_fear_sec <= 30)]
        take(pool.sort_values(["nearest_fear_sec", "fear_rank", "face_id"],
                              ascending=[True, False, True]), n, "near")
    for split, n in MODEL.items():
        take(d[d.split == split].sort_values(["fear_rank", "face_id"],
                                               ascending=[False, True]), n, "model")
    sample = pd.DataFrame([r._asdict() for r in picks])
    # Shuffle, so the reviewer cannot tell how a face was selected (blinded review).
    sample = sample.iloc[np.random.default_rng(20261121).permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "order", np.arange(1, len(sample) + 1))
    sample[["order", "face_id", "founder_id", "split", "window", "path"]].to_csv(
        OUT / "candidates.csv", index=False, lineterminator="\n")
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    for i in range(0, len(sample), 12):
        sheet = Image.new("RGB", (960, 1400), "white")
        for j, row in enumerate(sample.iloc[i:i + 12].itertuples()):
            crop = Image.open(ROOT / row.path).convert("RGB")
            crop.thumbnail((320, 320))
            x, y = (j % 3) * 320, (j // 3) * 350
            sheet.paste(crop, (x + (320 - crop.width) // 2,
                               y + (320 - crop.height) // 2))
            ImageDraw.Draw(sheet).text((x + 3, y + 322), str(row.order),
                                       fill="black", font=font)
        sheet.save(OUT / f"sheet_{i // 12 + 1:02d}.jpg", quality=87)
    print(f"Prepared {len(sample)} candidates from {sample.founder_id.nunique()} founders")
    print("Split:", sample.split.value_counts().to_dict())
    print("Temporary review files:", OUT)


if __name__ == "__main__":
    main()
