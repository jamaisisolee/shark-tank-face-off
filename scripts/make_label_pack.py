"""Zip only the crops a teammate needs for labelling (not the whole 13 GB data folder).

Packs every crop listed in the labelling sample, with the same relative paths, so unzipping in
the repo folder puts them exactly where label_tool.py looks.

Output: data/label_pack_<sample name>.zip   (Round 1: 630 crops, ~14 MB)
Usage: uv run scripts/make_label_pack.py [--sample annotations/label_round1.csv]
Teammate: unzip in the repo folder, e.g.  unzip label_pack_label_round1.zip -d <repo folder>
"""

import argparse
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="annotations/label_round1.csv")
    a = ap.parse_args()
    paths = pd.read_csv(ROOT / a.sample).path.tolist()
    missing = [p for p in paths if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} crops missing, e.g. {missing[0]}")
    out = ROOT / "data" / f"label_pack_{Path(a.sample).stem}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:  # JPEGs don't compress further
        for p in paths:
            z.write(ROOT / p, arcname=p)
    print(f"Wrote {out}: {len(paths)} crops, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
