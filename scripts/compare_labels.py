"""Compare two annotators' expression labels (calibration review and Gate B agreement).

Reads annotations/labels/<annotator>.csv (newest row per face wins, so `b`-back corrections
count), keeps faces both labelled in the chosen round, and prints:
  - agreement % and Cohen's kappa on the label (and on each tag)
  - a confusion table (rows = first annotator, columns = second)
Writes:
  data/qc/disagreements_<round>.csv   order, face_id, both labels and tags (for the discussion)
  data/qc/disagreements_<round>.jpg   contact sheet of the disagreeing crops, labels written on

Usage: uv run scripts/compare_labels.py --round cal --annotators jan cecilia
       [--sample annotations/label_round1.csv] [--only-order 1-50]
"""

import argparse

import cv2
import numpy as np
import pandas as pd

from label_tool import LABELS_DIR, ROOT, read_img

TAGS = ["talking", "turned", "occluded"]
TILE = 240


def load(annotator: str, rnd: str) -> pd.DataFrame:
    f = LABELS_DIR / f"{annotator}.csv"
    if not f.exists():
        raise SystemExit(f"No labels from '{annotator}' yet ({f}).")
    d = pd.read_csv(f, dtype={"round": str})
    # Rows labelled from the combined queue carry round "auto": map them back to their source round.
    if (d["round"] == "auto").any():
        combined = pd.read_csv(ROOT / "annotations/label_new_combined.csv", dtype={"source_round": str})
        if combined.face_id.duplicated().any():
            raise SystemExit("Combined sample has duplicate face IDs")
        source_round = combined.set_index("face_id")["source_round"]
        auto = d["round"] == "auto"
        mapped = d.loc[auto, "face_id"].map(source_round)
        if mapped.isna().any():
            raise SystemExit(f"{f} contains auto-round faces outside the combined sample")
        d.loc[auto, "round"] = mapped.to_numpy()
    d = d[d["round"] == rnd].drop_duplicates("face_id", keep="last")
    return d.set_index("face_id")[["label", *TAGS]]


def kappa(a: pd.Series, b: pd.Series) -> float:
    """Cohen's kappa for two raters over the same items."""
    cats = sorted(set(a) | set(b), key=str)
    t = pd.crosstab(a, b).reindex(index=cats, columns=cats, fill_value=0).to_numpy(float)
    n = t.sum()
    po = np.trace(t) / n                          # observed agreement
    pe = (t.sum(1) * t.sum(0)).sum() / n**2       # agreement expected by chance from each rater's label mix
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def sheet(rows: pd.DataFrame, names: list[str], out) -> None:
    tiles = []
    for r in rows.itertuples():
        img = cv2.resize(read_img(ROOT / r.path), (TILE, TILE))
        bar = np.full((48, TILE, 3), 245, np.uint8)
        for j, n in enumerate(names):
            tg = "".join(t[0] for t in TAGS if getattr(r, f"{t}_{n}") == 1)
            txt = f"{n}: {getattr(r, f'label_{n}')}" + (f" [{tg}]" if tg else "")
            cv2.putText(bar, txt, (6, 18 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
        tile = np.vstack([img, bar])
        cv2.putText(tile, f"#{r.order}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    cols = 5
    tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)   # pad the last row with blank tiles
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", required=True, help="e.g. cal or 1")
    ap.add_argument("--annotators", nargs=2, required=True)
    ap.add_argument("--sample", default="annotations/label_round1.csv")
    ap.add_argument("--only-order", default="")
    a = ap.parse_args()
    n1, n2 = [x.lower() for x in a.annotators]

    s = pd.read_csv(ROOT / a.sample)[["order", "face_id", "path"]]
    if a.only_order:
        lo, hi = map(int, a.only_order.split("-"))
        s = s[s.order.between(lo, hi)]
    d = s.join(load(n1, a.round).add_suffix(f"_{n1}"), on="face_id", how="inner") \
         .join(load(n2, a.round).add_suffix(f"_{n2}"), on="face_id", how="inner").sort_values("order")
    if d.empty:
        raise SystemExit("No faces labelled by both annotators in this round/subset.")

    l1, l2 = d[f"label_{n1}"], d[f"label_{n2}"]
    agree = (l1 == l2)
    print(f"Round {a.round}: {len(d)} crops labelled by both {n1} and {n2}")
    print(f"Label agreement: {agree.sum()}/{len(d)} = {agree.mean():.0%}   Cohen's kappa = {kappa(l1, l2):.2f}")
    for t in TAGS:
        x, y = d[f"{t}_{n1}"], d[f"{t}_{n2}"]
        k = kappa(x, y)
        print(f"  tag {t:9s} agreement {(x == y).mean():.0%}   kappa " + ("n/a (tag never used)" if k != k else f"{k:.2f}"))
    print(f"\nConfusion (rows = {n1}, columns = {n2}):")
    print(pd.crosstab(l1.rename(n1), l2.rename(n2), margins=True).to_string())

    dis = d[~agree]
    out = ROOT / "data" / "qc"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["order", "face_id", f"label_{n1}", f"label_{n2}"] + [f"{t}_{n}" for t in TAGS for n in (n1, n2)]
    dis[cols].to_csv(out / f"disagreements_{a.round}.csv", index=False, lineterminator="\n")
    if len(dis):
        sheet(dis, [n1, n2], out / f"disagreements_{a.round}.jpg")
        print(f"\n{len(dis)} disagreements -> {out / f'disagreements_{a.round}.jpg'} (+ .csv)")
    else:
        print("\nNo label disagreements.")


if __name__ == "__main__":
    main()
