"""Select a blinded Round 2 sample using independent HSEmotion scores.

Six guide labels remain unchanged. Selection targets surprised, sad, fear and angry
without deciding whether any classes will later be merged. Each split gets 80%
targeted crops and 20% random crops. No Round 1 face or shot is reused.
Run: .venv/bin/python scripts/sample_round2.py
"""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "annotations/label_round2.csv"
AUDIT = ROOT / "data/qc/round2_selection.csv"
SEED = 20261116
QUOTAS = {"support": 30, "validation": 12, "test": 18}  # per target class
TARGETS = ("surprised", "sad", "fear", "angry")
RANDOM_QUOTAS = {"support": 30, "validation": 12, "test": 18}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite.")
    rng = np.random.default_rng(SEED)
    ff = pd.read_parquet(ROOT / "data/faces/founder_faces.parquet")
    crops = pd.read_parquet(ROOT / "data/crops/crops.parquet")[["face_id", "path"]]
    scores = pd.read_parquet(ROOT / "data/faces/round2_scores.parquet")
    splits = pd.read_csv(ROOT / "annotations/splits.csv")[["dataset_pitch_number", "split"]]
    d = ff.loc[ff.good_quality].merge(crops, on="face_id", validate="one_to_one")
    d = d.merge(scores, on="face_id", validate="one_to_one").merge(splits, on="dataset_pitch_number")
    round1 = pd.read_csv(ROOT / "annotations/label_round1.csv")
    first = d[d.face_id.isin(round1.face_id)]
    if len(first) != len(round1):
        raise SystemExit("Round 1 faces are missing from the score table")
    d = d[~d.face_id.isin(round1.face_id)].copy()
    d["shot_key"] = d.dataset_pitch_number.astype(str) + ":" + d.shot_id.astype(str)
    used_shots = set(first.dataset_pitch_number.astype(str) + ":" + first.shot_id.astype(str))
    d = d[~d.shot_key.isin(used_shots)]
    picks = []
    founder_total = Counter()
    founder_target = Counter()

    def take(pool: pd.DataFrame, n: int, selection: str) -> None:
        count = 0
        for row in pool.itertuples():
            if count == n:
                break
            if row.shot_key in used_shots or founder_total[row.founder_id] >= 7:
                continue
            if selection != "random" and founder_target[row.founder_id, selection] >= 2:
                continue
            used_shots.add(row.shot_key)
            founder_total[row.founder_id] += 1
            if selection != "random":
                founder_target[row.founder_id, selection] += 1
            picks.append((row, selection))
            count += 1
        if count != n:
            raise SystemExit(f"Only {count}/{n} eligible for {selection}; adjust quotas or caps")

    for split, n in QUOTAS.items():
        group = d[d.split == split]
        for target in TARGETS:
            ordered = group.sort_values([target, "face_id"], ascending=[False, True])
            take(ordered, n, target)
    for split, n in RANDOM_QUOTAS.items():
        group = d[d.split == split]
        take(group.iloc[rng.permutation(len(group))], n, "random")

    sample = pd.DataFrame([r._asdict() | {"selection": sel} for r, sel in picks])
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "order", np.arange(1, len(sample) + 1))
    sample[["order", "face_id", "founder_id", "split", "window", "path"]].to_csv(
        OUT, index=False, lineterminator="\n")
    sample[["order", "face_id", "founder_id", "split", "window", "selection", *TARGETS]].to_csv(
        AUDIT, index=False, lineterminator="\n")
    print(f"Wrote {len(sample)} crops, {sample.founder_id.nunique()} founders: {OUT}")
    print("Split:", sample.split.value_counts().to_dict())
    print("Selection:", sample.selection.value_counts().to_dict())
    print("Window:", sample.window.value_counts().to_dict())


if __name__ == "__main__":
    main()
