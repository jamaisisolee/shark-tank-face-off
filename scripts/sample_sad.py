"""Select unseen, blinded sadness candidates for guide-based visual labelling."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "annotations/label_sad1.csv"
AUDIT = ROOT / "data/qc/sad1_selection.csv"
SEED = 20261120
NEAR = {"validation": 8, "support": 20, "test": 10}
MODEL = {"validation": 126, "support": 56, "test": 50}
RANDOM = {"validation": 10, "support": 10, "test": 10}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite")
    rng = np.random.default_rng(SEED)
    ff = pd.read_parquet(ROOT / "data/faces/founder_faces.parquet")
    crops = pd.read_parquet(ROOT / "data/crops/crops.parquet")[["face_id", "path"]]
    splits = pd.read_csv(ROOT / "annotations/splits.csv")[["dataset_pitch_number", "split"]]
    d = ff.loc[ff.good_quality].merge(crops, on="face_id", validate="one_to_one")
    d = d.merge(splits, on="dataset_pitch_number")
    for name, path in (("b0", "round2_scores.parquet"),
                       ("afew", "enet_b0_8_best_afew_scores.parquet")):
        scores = pd.read_parquet(ROOT / "data/faces" / path)[["face_id", "sad"]]
        d = d.merge(scores.rename(columns={"sad": "sad_" + name}),
                    on="face_id", validate="one_to_one")
    d["shot_key"] = d.dataset_pitch_number.astype(str) + ":" + d.shot_id.astype(str)
    names = ["label_round1.csv", "label_round2.csv", "label_rare1.csv",
             "label_rare2.csv", "label_fear1.csv"]
    previous = pd.concat([pd.read_csv(ROOT / "annotations" / name) for name in names])
    prior = d[d.face_id.isin(previous.face_id)]
    if len(prior) != len(previous):
        raise SystemExit("Prior sampled faces missing from score table")
    # Never reuse a camera shot already used by an earlier sample (its frames are near-duplicates).
    used = set(prior.shot_key)
    d = d[~d.shot_key.isin(used)].copy()

    r1 = pd.read_csv(ROOT / "annotations/expression_labels.csv")[["face_id", "label"]]
    jan = pd.read_csv(ROOT / "annotations/labels/jan.csv", dtype={"round": str})
    more = jan[jan["round"].isin(["2", "3", "4", "5"])]
    examples = pd.concat([r1, more[["face_id", "label"]]])
    examples = examples[examples.label == "sad"].merge(
        ff[["face_id", "founder_id", "t_episode"]], on="face_id")
    # Seconds to the same founder's nearest face already labelled sad: expressions cluster in time.
    d["nearest_sad_sec"] = np.inf
    for founder, group in examples.groupby("founder_id"):
        mask = d.founder_id == founder
        if mask.any():
            t = d.loc[mask, "t_episode"].to_numpy()
            d.loc[mask, "nearest_sad_sec"] = np.abs(
                t[:, None] - group.t_episode.to_numpy()[None, :]).min(axis=1)
    d["sad_rank"] = np.sqrt(d.sad_b0 * d.sad_afew)   # geometric mean: high only when both models agree
    d.loc[d.window == "post_decision", "sad_rank"] *= 1.10

    picks = []
    founder_total = Counter()
    founder_near = Counter()

    def take(pool: pd.DataFrame, n: int, selection: str) -> None:
        count = 0
        for row in pool.itertuples():
            if count == n:
                break
            # At most one face per shot and 8 per founder (fewer for "near" picks).
            if row.shot_key in used or founder_total[row.founder_id] >= 8:
                continue
            if selection == "near" and founder_near[row.founder_id] >= 3:
                continue
            used.add(row.shot_key)
            founder_total[row.founder_id] += 1
            if selection == "near":
                founder_near[row.founder_id] += 1
            picks.append((row, selection))
            count += 1
        if count != n:
            raise SystemExit(f"Only {count}/{n} eligible for {selection}")

    # "near": faces within 30 s of a known sad face of the same founder, closest first.
    for split, n in NEAR.items():
        pool = d[(d.split == split) & (d.nearest_sad_sec <= 30)]
        take(pool.sort_values(["nearest_sad_sec", "sad_rank", "face_id"],
                              ascending=[True, False, True]), n, "near")
    for split, n in RANDOM.items():
        pool = d[d.split == split]
        take(pool.iloc[rng.permutation(len(pool))], n, "random")
    for split, n in MODEL.items():
        take(d[d.split == split].sort_values(["sad_rank", "face_id"],
                                               ascending=[False, True]), n, "model")

    sample = pd.DataFrame([r._asdict() | {"selection": selection}
                           for r, selection in picks])
    # Shuffle, so annotators cannot tell how a face was selected (blinded labelling).
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "order", np.arange(1, len(sample) + 1))
    sample[["order", "face_id", "founder_id", "split", "window", "path"]].to_csv(
        OUT, index=False, lineterminator="\n")
    sample[["order", "face_id", "founder_id", "split", "window", "selection",
            "nearest_sad_sec", "sad_rank"]].to_csv(AUDIT, index=False,
                                                    lineterminator="\n")
    print(f"Wrote {len(sample)} crops, {sample.founder_id.nunique()} founders: {OUT}")
    print("Split:", sample.split.value_counts().to_dict())
    print("Selection:", sample.selection.value_counts().to_dict())


if __name__ == "__main__":
    main()
