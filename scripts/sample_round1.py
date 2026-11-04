"""Step 5.3: Round 1 labelling sample (random, stratified) -> measures the real class mix.

Per founder: PER_FOUNDER good-quality crops from distinct shots, spread evenly over the
founder's whole time on screen (all windows, incl. post_decision: allowed for CV), one random
face per chosen shot. Seeded, so it is reproducible. The labelling order is shuffled across
founders, and the tool never shows founder, pitch, window or outcome (avoids biasing labels).

Output: annotations/label_round1.csv   order, face_id, founder_id, split, window, path
Refuses to overwrite the file (it defines what gets labelled).
Usage: uv run scripts/sample_round1.py
"""

import sys

import numpy as np
import pandas as pd

from cluster_faces import ROOT

OUT = ROOT / "annotations" / "label_round1.csv"
PER_FOUNDER = 7
SEED = 11


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite.")
    rng = np.random.default_rng(SEED)
    ff = pd.read_parquet(ROOT / "data" / "faces" / "founder_faces.parquet")
    crops = pd.read_parquet(ROOT / "data" / "crops" / "crops.parquet")[["face_id", "path"]]
    splits = pd.read_csv(ROOT / "annotations" / "splits.csv")[["dataset_pitch_number", "split"]]
    d = ff[ff.good_quality].merge(crops, on="face_id").merge(splits, on="dataset_pitch_number")

    picks = []
    for fid, g in d.groupby("founder_id", sort=True):
        shots = g.groupby("shot_id").t_episode.min().sort_values()
        n = min(PER_FOUNDER, len(shots))
        # evenly spaced positions in time order, jittered within each stretch
        edges = np.linspace(0, len(shots), n + 1)
        idx = [int(rng.integers(int(lo), max(int(lo) + 1, int(hi)))) for lo, hi in zip(edges[:-1], edges[1:])]
        for shot in shots.index[idx]:
            cand = g[g.shot_id == shot]
            picks.append(cand.iloc[int(rng.integers(len(cand)))])
    s = pd.DataFrame(picks)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s["order"] = np.arange(1, len(s) + 1)
    s[["order", "face_id", "founder_id", "split", "window", "path"]].to_csv(OUT, index=False, lineterminator="\n")

    print(f"Wrote {OUT}: {len(s)} crops, {s.founder_id.nunique()} founders")
    print("By split:", s.split.value_counts().to_dict())
    print("By window:", s.window.value_counts().to_dict())


if __name__ == "__main__":
    main()
