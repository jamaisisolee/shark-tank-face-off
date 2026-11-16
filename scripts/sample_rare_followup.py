"""Focused follow-up search for sparse fear and sadness splits.

Ranks unseen shots using two expression models plus temporal proximity to prior
guide-labelled examples of the same class and founder. Selection is blinded in
the output sample; scores and candidate class stay in git-ignored data/qc.
"""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "annotations/label_rare2.csv"
AUDIT = ROOT / "data/qc/rare2_selection.csv"
SEED = 20261118
QUOTAS = [("test", "fear", 65), ("test", "sad", 35),
          ("validation", "sad", 35), ("support", "fear", 25)]
RANDOM_QUOTAS = {"support": 5, "validation": 5, "test": 10}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite")
    rng = np.random.default_rng(SEED)
    ff = pd.read_parquet(ROOT / "data/faces/founder_faces.parquet")
    crops = pd.read_parquet(ROOT / "data/crops/crops.parquet")[["face_id", "path"]]
    b0 = pd.read_parquet(ROOT / "data/faces/round2_scores.parquet")
    b2 = pd.read_parquet(ROOT / "data/faces/enet_b2_8_scores.parquet")
    splits = pd.read_csv(ROOT / "annotations/splits.csv")[["dataset_pitch_number", "split"]]
    d = ff.loc[ff.good_quality].merge(crops, on="face_id", validate="one_to_one")
    d = d.merge(b0, on="face_id", validate="one_to_one")
    d = d.merge(b2, on="face_id", validate="one_to_one", suffixes=("_b0", "_b2"))
    d = d.merge(splits, on="dataset_pitch_number")
    d["shot_key"] = d.dataset_pitch_number.astype(str) + ":" + d.shot_id.astype(str)
    samples = ["label_round1.csv", "label_round2.csv", "label_rare1.csv"]
    prior_sample = pd.concat([pd.read_csv(ROOT / "annotations" / name) for name in samples])
    prior = d[d.face_id.isin(prior_sample.face_id)]
    if len(prior) != len(prior_sample):
        raise SystemExit("Prior sampled faces missing from score table")
    used = set(prior.shot_key)
    d = d[~d.shot_key.isin(used)].copy()
    r1 = pd.read_csv(ROOT / "annotations/expression_labels.csv")[["face_id", "label"]]
    jan = pd.read_csv(ROOT / "annotations/labels/jan.csv", dtype={"round": str})
    more = jan[jan["round"].isin(["2", "3"])].drop_duplicates(["round", "face_id"], keep="last")
    labelled = pd.concat([r1, more[["face_id", "label"]]]).merge(
        ff[["face_id", "founder_id", "t_episode"]], on="face_id")
    for target in ("fear", "sad"):
        d[target + "_rank"] = np.sqrt(d[target + "_b0"] * d[target + "_b2"])
        examples = labelled[labelled.label == target]
        nearest = np.full(len(d), np.inf)
        for founder, group in examples.groupby("founder_id"):
            ix = np.flatnonzero(d.founder_id.to_numpy() == founder)
            if len(ix):
                nearest[ix] = np.abs(d.iloc[ix].t_episode.to_numpy()[:, None] -
                                     group.t_episode.to_numpy()[None, :]).min(axis=1)
        d[target + "_rank"] += 0.18 * np.exp(-nearest / 12)
    d.loc[d.window == "qa", "fear_rank"] *= 1.10
    d.loc[d.window == "post_decision", "sad_rank"] *= 1.10

    picks = []
    founder_total = Counter()
    founder_target = Counter()

    def take(pool: pd.DataFrame, n: int, selection: str) -> None:
        count = 0
        for row in pool.itertuples():
            if count == n:
                break
            if row.shot_key in used or founder_total[row.founder_id] >= 7:
                continue
            if selection != "random" and founder_target[row.founder_id, selection] >= 3:
                continue
            used.add(row.shot_key)
            founder_total[row.founder_id] += 1
            if selection != "random":
                founder_target[row.founder_id, selection] += 1
            picks.append((row, selection))
            count += 1
        if count != n:
            raise SystemExit(f"Only {count}/{n} eligible for {selection}")

    for split, target, n in QUOTAS:
        group = d[d.split == split]
        take(group.sort_values([target + "_rank", "face_id"], ascending=[False, True]), n, target)
    for split, n in RANDOM_QUOTAS.items():
        group = d[d.split == split]
        take(group.iloc[rng.permutation(len(group))], n, "random")
    sample = pd.DataFrame([r._asdict() | {"selection": sel} for r, sel in picks])
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "order", np.arange(1, len(sample) + 1))
    sample[["order", "face_id", "founder_id", "split", "window", "path"]].to_csv(
        OUT, index=False, lineterminator="\n")
    sample[["order", "face_id", "founder_id", "split", "window", "selection",
            "fear_rank", "sad_rank"]].to_csv(AUDIT, index=False, lineterminator="\n")
    print(f"Wrote {len(sample)} crops, {sample.founder_id.nunique()} founders: {OUT}")
    print("Split:", sample.split.value_counts().to_dict())
    print("Selection:", sample.selection.value_counts().to_dict())


if __name__ == "__main__":
    main()
