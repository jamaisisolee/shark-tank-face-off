"""Person-disjoint splits for the CV experiments (RQ1).

Whole pitches are assigned to a split, so co-founders always share a split and nobody appears
in two splits. Targets (founders): support ~50%, validation ~20%, test ~30%.
Among N_TRIES seeded random assignments, keep the one closest to the targets AND balanced on
on-screen outcome, season and pitcher gender (metadata), with every split covering >= 4 seasons.

The split is fixed once written: the script refuses to overwrite annotations/splits.csv
(delete it by hand to redo, before any labels are used).

Output: annotations/splits.csv   dataset_pitch_number, company, n_founders, split
Usage: uv run scripts/make_splits.py
"""

import sys

import numpy as np
import pandas as pd

from cluster_faces import META, ROOT

PITCHES = ROOT / "annotations" / "pitches.csv"
OUT = ROOT / "annotations" / "splits.csv"
TARGET = {"support": 0.5, "validation": 0.2, "test": 0.3}
N_TRIES = 20000
SEED = 2026


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; splits are fixed. Delete it by hand to redo.")
    p = pd.read_csv(PITCHES)
    meta = pd.read_csv(META).set_index("Pitch Number")
    p["season"] = p.episode_id.str[1:3].astype(int)   # "S04E01" -> 4
    p["gender"] = p.dataset_pitch_number.map(meta["Pitchers Gender"]).fillna("unknown")
    n_total = p.n_founders.sum()
    names = list(TARGET)
    want = np.array([TARGET[k] for k in names])

    def share(col: str, a: np.ndarray) -> np.ndarray:
        """Founder-weighted distribution of `col` per split, as rows of proportions."""
        t = pd.crosstab(a, p[col], values=p.n_founders, aggfunc="sum").fillna(0)
        t = t.reindex(range(len(names)), fill_value=0)
        return (t.T / t.sum(axis=1).replace(0, 1)).T.to_numpy()

    # The founder-weighted outcome and gender mix of the whole sample: what each split should match.
    overall = {c: p.groupby(c).n_founders.sum().div(n_total).to_numpy() for c in ["onscreen_outcome", "gender"]}
    rng = np.random.default_rng(SEED)
    best, best_score = None, np.inf
    for _ in range(N_TRIES):
        # One random assignment of whole PITCHES (never single founders) to splits, in the target ratio.
        a = rng.choice(len(names), size=len(p), p=want)
        size = np.bincount(a, weights=p.n_founders, minlength=len(names)) / n_total
        seasons = pd.Series(p.season.to_numpy()).groupby(a).nunique().reindex(range(len(names)), fill_value=0)
        if (seasons < 4).any():   # every split must cover at least 4 seasons
            continue
        # Lower is better: distance from the 50/20/30 founder sizes (weighted 4x, the main goal)
        # plus distance from the overall outcome and gender mix.
        score = 4 * np.abs(size - want).sum()
        for c in ["onscreen_outcome", "gender"]:
            score += np.abs(share(c, a) - overall[c]).sum()
        if score < best_score:
            best, best_score = a, score
    p["split"] = np.array(names)[best]
    p[["dataset_pitch_number", "company", "n_founders", "split"]].sort_values(
        ["split", "dataset_pitch_number"]).to_csv(OUT, index=False, lineterminator="\n")

    print(f"Wrote {OUT} (score {best_score:.3f})")
    print(p.groupby("split").agg(pitches=("company", "size"), founders=("n_founders", "sum"),
                                 seasons=("season", "nunique")).loc[names].to_string())
    for c in ["onscreen_outcome", "season", "gender"]:
        print()
        print(pd.crosstab(p.split, p[c], values=p.n_founders, aggfunc="sum").fillna(0).astype(int).loc[names].to_string())


if __name__ == "__main__":
    main()
