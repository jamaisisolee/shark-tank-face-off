"""Select a third, blinded search batch for rare guide expressions.

Uses agreement between two independent HSEmotion candidate models; their scores
are for finding crops, never reference labels. Every reviewed image should receive
a guide label, including neutral and uncertain. Refuses to overwrite the sample.
"""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "annotations/label_rare1.csv"
AUDIT = ROOT / "data/qc/rare1_selection.csv"
SEED = 20261117
TARGETS = ("surprised", "angry", "sad", "fear")
QUOTAS = {"support": 20, "validation": 15, "test": 45}  # per class
RANDOM_QUOTAS = {"support": 20, "validation": 8, "test": 12}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite.")
    rng = np.random.default_rng(SEED)
    ff = pd.read_parquet(ROOT / "data/faces/founder_faces.parquet")
    crops = pd.read_parquet(ROOT / "data/crops/crops.parquet")[["face_id", "path"]]
    b0 = pd.read_parquet(ROOT / "data/faces/round2_scores.parquet")
    b2 = pd.read_parquet(ROOT / "data/faces/enet_b2_8_scores.parquet")
    splits = pd.read_csv(ROOT / "annotations/splits.csv")[["dataset_pitch_number", "split"]]
    d = ff.loc[ff.good_quality].merge(crops, on="face_id", validate="one_to_one")
    d = d.merge(b0, on="face_id", validate="one_to_one", suffixes=("", "_b0"))
    d = d.merge(b2, on="face_id", validate="one_to_one", suffixes=("_b0", "_b2"))
    d = d.merge(splits, on="dataset_pitch_number")
    d["shot_key"] = d.dataset_pitch_number.astype(str) + ":" + d.shot_id.astype(str)
    previous = pd.concat([pd.read_csv(ROOT / f"annotations/label_round{i}.csv") for i in (1, 2)])
    prior = d[d.face_id.isin(previous.face_id)]
    if len(prior) != len(previous):
        raise SystemExit("A prior sampled face is missing from the score table")
    # Never reuse a camera shot already used by an earlier sample (its frames are near-duplicates).
    used = set(prior.shot_key)
    d = d[~d.shot_key.isin(used)].copy()
    for target in TARGETS:
        # Geometric mean of the two models' scores: high only when both models agree.
        d[target + "_rank"] = np.sqrt(d[target + "_b0"] * d[target + "_b2"])
    # Existing rare labels occur most often in these windows. A small boost
    # searches them first without excluding any other window.
    d.loc[d.window == "qa", "fear_rank"] *= 1.15
    d.loc[d.window == "post_decision", "sad_rank"] *= 1.15

    picks = []
    founder_total = Counter()
    founder_target = Counter()

    def take(pool: pd.DataFrame, n: int, selection: str) -> None:
        found = 0
        for row in pool.itertuples():
            if found == n:
                break
            # At most one face per shot and 10 per founder, and 2 per founder per target class.
            if row.shot_key in used or founder_total[row.founder_id] >= 10:
                continue
            if selection != "random" and founder_target[row.founder_id, selection] >= 2:
                continue
            used.add(row.shot_key)
            founder_total[row.founder_id] += 1
            if selection != "random":
                founder_target[row.founder_id, selection] += 1
            picks.append((row, selection))
            found += 1
        if found != n:
            raise SystemExit(f"Only {found}/{n} eligible for {selection}")

    for split, n in QUOTAS.items():
        group = d[d.split == split]
        for target in TARGETS:
            take(group.sort_values([target + "_rank", "face_id"], ascending=[False, True]), n, target)
    for split, n in RANDOM_QUOTAS.items():
        group = d[d.split == split]
        take(group.iloc[rng.permutation(len(group))], n, "random")

    sample = pd.DataFrame([r._asdict() | {"selection": sel} for r, sel in picks])
    # Shuffle, so annotators cannot tell how a face was selected (blinded labelling).
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "order", np.arange(1, len(sample) + 1))
    sample[["order", "face_id", "founder_id", "split", "window", "path"]].to_csv(
        OUT, index=False, lineterminator="\n")
    sample[["order", "face_id", "founder_id", "split", "window", "selection",
            *[x + "_rank" for x in TARGETS]]].to_csv(AUDIT, index=False, lineterminator="\n")
    print(f"Wrote {len(sample)} crops, {sample.founder_id.nunique()} founders: {OUT}")
    print("Split:", sample.split.value_counts().to_dict())
    print("Selection:", sample.selection.value_counts().to_dict())


if __name__ == "__main__":
    main()
