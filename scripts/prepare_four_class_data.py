"""Build four-class manifests without changing the six-class annotation files.

Final adjudicated labels take precedence; Jan's reviewed labels fill unfinished rounds.
Round 7 is a positive-only search and is deliberately outside this dataset.
"""

from pathlib import Path

import pandas as pd

from make_support_train_subset import spread_across_founders


ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS = ROOT / "annotations"
OUT = ANNOTATIONS / "four_class"
SAMPLES = [
    "label_round1.csv", "label_round2.csv", "label_rare1.csv",
    "label_rare2.csv", "label_fear1.csv", "label_sad1.csv",
]
MAP = {
    "neutral": "neutral", "happy": "happy", "surprised": "surprised",
    "angry": "negative", "sad": "negative", "fear": "negative",
}
FIELDS = [
    "face_id", "founder_id", "split", "round", "order", "window", "path",
    "label_six", "label", "label_source", "talking", "turned", "occluded",
    "selection_group",
]


def main() -> None:
    # Every face shown to annotators, tagged with the round (sample file) it came from.
    samples = pd.concat(
        [pd.read_csv(ANNOTATIONS / name).assign(round=str(i + 1))
         for i, name in enumerate(SAMPLES)], ignore_index=True
    )
    if samples.face_id.duplicated().any():
        raise ValueError("Sample face IDs overlap across rounds")

    # Final labels: adjudicated by the team, Rounds 1-6.
    final = pd.read_csv(ANNOTATIONS / "expression_labels.csv", dtype={"round": str})
    final = final[final["round"].isin([str(i) for i in range(1, 7)])].copy()
    if final.duplicated(["face_id", "round"]).any():
        raise ValueError("Duplicate final labels")
    final["label_source"] = "adjudicated"

    # Jan's reviewed labels: the fallback for any face without an adjudicated label (newest row wins).
    jan = pd.read_csv(ANNOTATIONS / "labels/jan.csv", dtype={"round": str})
    jan = jan[jan["round"].isin([str(i) for i in range(1, 7)])].copy()
    jan = jan.drop_duplicates(["face_id", "round"], keep="last")
    jan["label_source"] = "jan_reviewed"

    label_fields = ["face_id", "round", "label", "label_source",
                    "talking", "turned", "occluded"]
    labels = pd.concat([jan[label_fields], final[label_fields]], ignore_index=True)
    # Adjudicated rows come after Jan's, so keep="last" prefers the adjudicated label.
    labels = labels.drop_duplicates(["face_id", "round"], keep="last")
    data = samples.merge(labels, on=["face_id", "round"], how="left", validate="one_to_one")
    if data.label.isna().any():
        raise ValueError(f"{data.label.isna().sum()} sampled faces lack labels")
    if set(data.label) - (set(MAP) | {"uncertain"}):
        raise ValueError("Unexpected six-class label")
    if (data.loc[data["round"] == "1", "label_source"] != "adjudicated").any():
        raise ValueError("Round 1 must be adjudicated")

    # Drop uncertain faces and collapse six classes to four (angry, sad, fear -> negative).
    data = data[data.label != "uncertain"].copy()
    data = data.rename(columns={"label": "label_six"})
    data["label"] = data.label_six.map(MAP)
    # Round 1 is the random sample; later rounds searched for rare classes ("targeted").
    data["selection_group"] = data["round"].map(
        lambda round_number: "round1_random" if round_number == "1" else "targeted"
    )
    data = data.sort_values(["round", "order", "face_id"])

    # Capped support set: at most 150 neutral and 120 happy faces, spread evenly over founders.
    support = data[data.split == "support"].copy()
    parts = [spread_across_founders(group, {"neutral": 150, "happy": 120}.get(label, len(group)))
             for label, group in support.groupby("label")]
    support_capped = pd.concat(parts).sort_values(["round", "order", "face_id"])

    outputs = {
        "manifest.csv": data,
        "support_pool.csv": support,
        "support_capped.csv": support_capped,
        "validation.csv": data[data.split == "validation"],
        # Both test sets come from the same 27 test founders.
        "test_round1_random.csv": data[(data.split == "test") & (data["round"] == "1")],
        "test_targeted.csv": data[(data.split == "test") & (data["round"] != "1")],
    }
    OUT.mkdir(exist_ok=True)
    for name, rows in outputs.items():
        rows[FIELDS].to_csv(OUT / name, index=False, lineterminator="\n")
        print(f"{name}: {len(rows)}; {rows.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
