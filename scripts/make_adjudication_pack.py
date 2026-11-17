"""Package everything a separate reviewer needs for Rounds 2–7 adjudication."""

import csv
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/adjudication_review_pack.zip"
SAMPLES = (
    "label_round2.csv",
    "label_rare1.csv",
    "label_rare2.csv",
    "label_fear1.csv",
    "label_sad1.csv",
    "label_fear_only.csv",
    "label_new_combined.csv",
)


def main() -> None:
    static = [
        "REVIEWER_INSTRUCTIONS.md",
        "LABELLING_GUIDE.md",
        "scripts/adjudicate.py",
        "scripts/review_all_new.py",
        "scripts/compare_labels.py",
        "scripts/label_tool.py",
        "annotations/labels/jan.csv",
        "annotations/labels/alissa.csv",
        *(f"annotations/{name}" for name in SAMPLES),
        *(f"data/qc/disagreements_{rnd}.{ext}" for rnd in range(2, 8)
          for ext in ("csv", "jpg")),
    ]
    samples = {}
    for name in SAMPLES[:-1]:
        with (ROOT / "annotations" / name).open(newline="") as f:
            samples.update({row["face_id"]: row["path"] for row in csv.DictReader(f)})
    crop_paths = set()
    for rnd in range(2, 8):
        with (ROOT / f"data/qc/disagreements_{rnd}.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                face_id = row["face_id"]
                if face_id not in samples:
                    raise SystemExit(f"Disagreement crop missing from samples: {face_id}")
                crop_paths.add(samples[face_id])
    if len(crop_paths) != 665:
        raise SystemExit(f"Expected 665 distinct disagreement crops, got {len(crop_paths)}")
    paths = sorted(set(static) | crop_paths)
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit(f"Missing pack file: {missing[0]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_STORED) as pack:
        for path in paths:
            pack.write(ROOT / path, arcname=path)
    print(f"Wrote {OUT}: {len(crop_paths)} disagreement crops, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
