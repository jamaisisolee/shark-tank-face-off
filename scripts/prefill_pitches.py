"""Prefill annotations/pitches.csv with one row per pitch from the Shark Tank US metadata.

Fills identifiers only. Timestamps and onscreen_outcome
are left blank for manual annotation; onscreen_outcome is an independent check on
the dataset's `Got Deal`, so it is deliberately not copied from it.

Usage: uv run scripts/prefill_pitches.py
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_episodes"
META = ROOT / "data" / "external" / "shark_tank_us.csv"
OUT = ROOT / "annotations" / "pitches.csv"

FIELDS = [
    "episode_id", "dataset_pitch_number", "company", "n_founders",
    "pitch_start", "presentation_end", "first_decision", "pitch_end",
    "onscreen_outcome", "notes",
]


def guess_n_founders(row: dict) -> str:
    """Best guess from metadata; blank when it cannot be determined. Verify on screen."""
    names = row["Entrepreneur Names"].strip()
    if names:
        # "A, B and C" -> 3; "Liz and Dan Holtz" -> 2
        return str(len(re.split(r",\s*(?:and\s+)?|\s+and\s+", names)))
    if row["Multiple Entrepreneurs"].strip() == "0":
        return "1"
    return ""


def main() -> None:
    if OUT.exists():
        with open(OUT) as f:
            if any(r.get(t) for r in csv.DictReader(f) for t in FIELDS[4:9]):
                sys.exit(f"{OUT} already contains annotations; refusing to overwrite.")

    episodes = {p.stem for p in RAW.glob("*.mkv")}
    with open(META, encoding="utf-8-sig") as f:
        meta = list(csv.DictReader(f))

    rows = []
    for r in meta:
        ep = f"S{int(r['Season Number']):02d}E{int(r['Episode Number']):02d}"
        if ep in episodes:
            rows.append({
                "episode_id": ep,
                "dataset_pitch_number": r["Pitch Number"],
                "company": r["Startup Name"],
                "n_founders": guess_n_founders(r),
            })
    rows.sort(key=lambda r: (r["episode_id"], int(r["dataset_pitch_number"])))

    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    missing = episodes - {r["episode_id"] for r in rows}
    print(f"wrote {len(rows)} rows for {len(episodes) - len(missing)} episodes")
    if missing:
        print("no metadata for:", sorted(missing))


if __name__ == "__main__":
    main()
