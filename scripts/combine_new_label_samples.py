"""Build one ordered labelling queue from the six post-Round-1 samples.

Keep source_round so answers remain compatible with the existing comparison,
adjudication, and export commands.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SAMPLES = [
    "label_round2.csv",
    "label_rare1.csv",
    "label_rare2.csv",
    "label_fear1.csv",
    "label_sad1.csv",
    "label_fear_only.csv",
]
OUT = ROOT / "annotations/label_new_combined.csv"


def main() -> None:
    parts = []
    for source_round, name in enumerate(SAMPLES, start=2):
        part = pd.read_csv(ROOT / "annotations" / name).sort_values("order")
        part["source_round"] = source_round
        parts.append(part)
    combined = pd.concat(parts, ignore_index=True)
    if combined.face_id.duplicated().any():
        raise SystemExit("Sample face IDs overlap; cannot combine")
    # One running order over all samples; source_round still records where each face came from.
    combined["order"] = range(1, len(combined) + 1)
    combined.to_csv(OUT, index=False, lineterminator="\n")
    print(f"Wrote {len(combined)} crops -> {OUT}")


if __name__ == "__main__":
    main()
