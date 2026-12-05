"""Per-pitch person clusters (non-Shark faces) + review sheets for founder confirmation.

Uses the per-pitch clusters from scripts/cluster_faces.py, keeping good-quality faces whose
shark_status (scripts/shark_gallery.py) is "not_shark". Within a pitch, clusters whose centroids
have cosine similarity >= MERGE_SIM are suggested as the same person (over-split, e.g. frontal
vs profile); HINT_SIM..MERGE_SIM is only shown as a "maybe" hint (0.41 pairs were different
people on the check sheet, 0.59 the same). Suggested persons are ranked by face count; the top n_founders become founders
1..n, the rest "other".

Outputs:
  data/qc/founder_review/<nn>_<episode>_<pitch>_<company>.jpg   one sheet per pitch
  annotations/founders.csv   manual (committed; never overwritten once any row is checked)

Review (per pitch sheet): edit only `role` / `founder` where the suggestion is wrong, then put
`y` in `checked` for every row of that pitch.
  role:    founder | other (helper, presenter, family, audience) | shark (missed Shark)
           | mixed (several people in one row) | ignore (not a usable face)
  founder: 1, 2, 3 within the pitch, only for role=founder; rows of the same person share it.

Usage: uv run scripts/founder_review.py
"""

import csv
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cluster_faces import ROOT, loose_crop

FACES = ROOT / "data" / "faces"
SHEETS = ROOT / "data" / "qc" / "founder_review"
OUT_CSV = ROOT / "annotations" / "founders.csv"
PITCHES = ROOT / "annotations" / "pitches.csv"

MERGE_SIM = 0.5
HINT_SIM = 0.4
THUMBS = 12
WIN_ABBR = {"presentation": "P", "qa": "Q", "post_decision": "D"}
FIELDS = ["episode_id", "dataset_pitch_number", "company", "n_founders", "pitch_cluster",
          "n_faces", "n_presentation", "n_qa", "n_post_decision", "merge_hint",
          "role", "founder", "checked"]


def merge_groups(cids: list[int], cents: np.ndarray) -> list[int]:
    """Union clusters whose centroid similarity >= MERGE_SIM; returns a group index per cluster."""
    # Union-find: each cluster starts as its own group; similar pairs are joined into one group.
    parent = list(range(len(cids)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    sim = cents @ cents.T
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            if sim[i, j] >= MERGE_SIM:
                parent[find(j)] = find(i)
    return [find(i) for i in range(len(cids))]


def spread(g: pd.DataFrame, n: int) -> pd.DataFrame:
    """n faces evenly spaced in time across the pitch (deterministic)."""
    g = g.sort_values("t_episode")
    idx = np.unique(np.linspace(0, len(g) - 1, min(n, len(g))).round().astype(int))
    return g.iloc[idx]


def render(pitch: pd.Series, rows: pd.DataFrame, faces: pd.DataFrame, path) -> None:
    T, label_w, head = 100, 260, 34
    sheet = Image.new("RGB", (label_w + THUMBS * T, head + len(rows) * T), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 4), f"{pitch.episode_id}  #{pitch.dataset_pitch_number}  {pitch.company}   "
                      f"n_founders = {pitch.n_founders}", fill="black")
    draw.text((6, 18), "letters on faces: P = presentation, Q = Q&A, D = after decision",
              fill="grey")
    for i, r in enumerate(rows.itertuples()):
        y = head + i * T
        sugg = f"founder {r.founder}" if r.role == "founder" else r.role
        draw.text((6, y + 6), f"cluster {r.pitch_cluster}", fill="black")
        draw.text((6, y + 24), f"{r.n_faces} faces (P {r.n_presentation} / Q {r.n_qa} / "
                               f"D {r.n_post_decision})", fill="black")
        draw.text((6, y + 42), f"suggested: {sugg}", fill="blue")
        if r.merge_hint:
            draw.text((6, y + 60), r.merge_hint, fill="darkred")
        g = faces[faces.pitch_cluster == r.pitch_cluster]
        for k, f in enumerate(spread(g, THUMBS).itertuples()):
            x = label_w + k * T
            sheet.paste(loose_crop(f, T), (x, y))
            draw.text((x + 3, y + 2), WIN_ABBR[f.window], fill="yellow")
        draw.line([(0, y + T - 1), (sheet.width, y + T - 1)], fill="grey")
    sheet.save(path, quality=88)


def main() -> None:
    if OUT_CSV.exists():
        with open(OUT_CSV) as f:
            if any(r.get("checked") for r in csv.DictReader(f)):
                sys.exit(f"{OUT_CSV} already has reviewed rows; refusing to overwrite.")

    faces = (pd.read_parquet(FACES / "faces.parquet")
               .merge(pd.read_parquet(FACES / "clusters.parquet"), on="face_id", validate="1:1")
               .merge(pd.read_parquet(FACES / "identity.parquet"), on="face_id", validate="1:1"))
    emb = np.load(FACES / "embeddings.npy")
    people = faces[faces.good_quality & (faces.shark_status == "not_shark")
                   & (faces.pitch_cluster >= 0)]
    pitches = pd.read_csv(PITCHES).sort_values("pitch_start").sort_values(
        "episode_id", kind="stable")  # air order within episode
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("*.jpg"):
        old.unlink()

    out = []
    for n, pitch in enumerate(pitches.itertuples(), 1):
        g = people[people.dataset_pitch_number == pitch.dataset_pitch_number]
        cids = sorted(g.pitch_cluster.unique())
        if not cids:
            print(f"  WARNING: no person clusters for #{pitch.dataset_pitch_number}")
            continue
        cents = []
        for c in cids:
            v = emb[g.index[g.pitch_cluster == c]].mean(0)
            cents.append(v / np.linalg.norm(v))
        cents = np.stack(cents)
        grp = merge_groups(cids, cents)
        sizes = g.groupby("pitch_cluster").size()
        wins = g.groupby(["pitch_cluster", "window"]).size().unstack(fill_value=0)
        # Rank the merged persons by face count: the n_founders largest are suggested as founders.
        gsize = pd.Series(sizes.loc[cids].to_numpy()).groupby(grp).sum()
        rank = {gid: r for r, gid in enumerate(gsize.sort_values(ascending=False, kind="stable").index)}
        sim = cents @ cents.T
        rows = []
        for i, c in enumerate(cids):
            r = rank[grp[i]]
            # Hints for the reviewer: clusters that look like the same person (or maybe).
            same = [f"{cids[j]} ({sim[i, j]:.2f})" for j in range(len(cids))
                    if j != i and sim[i, j] >= MERGE_SIM]
            maybe = [f"{cids[j]} ({sim[i, j]:.2f})" for j in range(len(cids))
                     if j != i and HINT_SIM <= sim[i, j] < MERGE_SIM]
            hint = "; ".join(([f"same person as {', '.join(same)}"] if same else [])
                             + ([f"maybe same as {', '.join(maybe)}"] if maybe else []))
            rows.append({
                "episode_id": pitch.episode_id, "dataset_pitch_number": pitch.dataset_pitch_number,
                "company": pitch.company, "n_founders": pitch.n_founders, "pitch_cluster": c,
                "n_faces": int(sizes[c]),
                "n_presentation": int(wins.loc[c].get("presentation", 0)),
                "n_qa": int(wins.loc[c].get("qa", 0)),
                "n_post_decision": int(wins.loc[c].get("post_decision", 0)),
                "merge_hint": hint,
                "role": "founder" if r < pitch.n_founders else "other",
                "founder": r + 1 if r < pitch.n_founders else "",
                "checked": "",
            })
        rows = pd.DataFrame(rows).sort_values(["n_faces", "pitch_cluster"], ascending=[False, True])
        slug = re.sub(r"[^A-Za-z0-9]+", "", pitch.company)[:20]
        render(pitch, rows, g, SHEETS / f"{n:02d}_{pitch.episode_id}_{pitch.dataset_pitch_number}_{slug}.jpg")
        out.append(rows)

    df = pd.concat(out, ignore_index=True)[FIELDS]
    df.to_csv(OUT_CSV, index=False, lineterminator="\n")
    per = df.groupby("dataset_pitch_number").agg(rows=("pitch_cluster", "size"),
                                                 nf=("n_founders", "first"))
    print(f"{len(df)} person clusters over {len(per)} pitches "
          f"({people.shape[0]} good non-Shark faces in clusters)")
    print(f"Pitches where rows == n_founders (quick check): {(per.rows == per.nf).sum()}; "
          f"rows with a merge hint: {(df.merge_hint != '').sum()}")
    print(f"Suggested: {(df.role == 'founder').sum()} founder rows, {(df.role == 'other').sum()} other")
    print(f"Sheets: {SHEETS}/\nReview and fill: {OUT_CSV}")


if __name__ == "__main__":
    main()
