"""Build a reproducible support-only training manifest with capped majorities.

Uses final labels wherever available and Jan's reviewed labels otherwise. No source
labels are changed, and validation/test faces are never included.
"""

import hashlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS = ROOT / "annotations"
OUT = ANNOTATIONS / "support_train_capped.csv"
SAMPLES = ["label_round1.csv", "label_round2.csv", "label_rare1.csv",
           "label_rare2.csv", "label_fear1.csv", "label_sad1.csv",
           "label_fear_only.csv"]
CAPS = {"neutral": 150, "happy": 120}
SEED = "support-cap-v1"
CLASSES = {"neutral", "happy", "surprised", "angry", "sad", "fear"}


def stable_key(value: str) -> str:
    # A seeded hash gives every face and founder a fixed pseudo-random rank, independent of file order.
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def spread_across_founders(group: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Take one crop per founder per pass until the class cap is reached."""
    if len(group) <= cap:
        return group
    by_founder = {
        founder: rows.sort_values("face_id", key=lambda col: col.map(stable_key))
        for founder, rows in group.groupby("founder_id")
    }
    founders = sorted(by_founder, key=lambda founder: stable_key(str(founder)))
    # Round robin: each founder's 1st face, then each founder's 2nd, ... so no founder dominates the cap.
    picked = []
    depth = 0
    while len(picked) < cap:
        for founder in founders:
            rows = by_founder[founder]
            if depth < len(rows):
                picked.append(rows.index[depth])
                if len(picked) == cap:
                    break
        depth += 1
    return group.loc[picked]


def main() -> None:
    samples = pd.concat([
        pd.read_csv(ANNOTATIONS / name).assign(round=str(i + 1))
        for i, name in enumerate(SAMPLES)
    ], ignore_index=True)
    if samples.face_id.duplicated().any():
        raise SystemExit("Duplicate sampled face_id")
    samples["round"] = samples["round"].astype(str)
    final = pd.read_csv(ANNOTATIONS / "expression_labels.csv", dtype={"round": str})
    final = final[["face_id", "round", "label"]].drop_duplicates(
        ["face_id", "round"], keep="last")
    final["label_source"] = "adjudicated"
    jan = pd.read_csv(ANNOTATIONS / "labels/jan.csv", dtype={"round": str})
    jan = jan[["face_id", "round", "label"]].drop_duplicates(
        ["face_id", "round"], keep="last")
    jan["label_source"] = "jan_reviewed"
    # Adjudicated labels come last, so they win over Jan's reviewed label for the same face.
    labels = pd.concat([jan, final]).drop_duplicates(
        ["face_id", "round"], keep="last")
    support = samples[samples.split == "support"].merge(
        labels, on=["face_id", "round"], how="left", validate="one_to_one")
    if support.label.isna().any():
        raise SystemExit(f"{support.label.isna().sum()} support crops lack labels")
    if not set(support.label).issubset(CLASSES | {"uncertain"}):
        raise SystemExit("Unexpected label")
    support = support[support.label != "uncertain"].copy()
    # Only the majority classes are capped; rare classes keep every face.
    parts = [spread_across_founders(group, CAPS.get(label, len(group)))
             for label, group in support.groupby("label")]
    out = pd.concat(parts).sort_values(["round", "order", "face_id"])
    fields = ["face_id", "founder_id", "split", "round", "order", "window",
              "path", "label", "label_source"]
    out[fields].to_csv(OUT, index=False, lineterminator="\n")
    print(f"Wrote {len(out)} support training faces to {OUT}")
    print("Before:", support.label.value_counts().to_dict())
    print("After:", out.label.value_counts().to_dict())
    print("Label sources:", out.label_source.value_counts().to_dict())


if __name__ == "__main__":
    main()
