"""Step 4.1: cluster face embeddings and find Shark candidates for manual labelling.

Two-stage clustering of good-quality faces (cheap, deterministic):
  1. Per pitch: average-linkage on ArcFace cosine distance -> pitch clusters (>= MIN_SIZE faces).
  2. Global: average-linkage on pitch-cluster centroids -> global clusters.
A global cluster seen in >= 2 pitches is a Shark/guest candidate (founders appear in one pitch
only). A name is suggested by matching the cluster's pitches to the metadata's per-pitch
"<Shark> Present" / "Guest Name" columns (Jaccard); the user confirms or corrects it.
Ties (e.g. "kevin|mark", both on every panel) must be resolved by looking at the sheet.

Outputs:
  data/faces/clusters.parquet          face_id, pitch_cluster, global_cluster (-1 = unclustered)
  data/qc/shark_clusters_<n>.jpg       one row per candidate cluster, faces from different pitches
  annotations/shark_clusters.csv       manual: fill `label` (committed; never overwritten once filled)

Label values: barbara, mark, lori, robert, daymond, kevin, guest_<surname>, not_shark, mixed,
ignore (not a usable face, e.g. back of head: excluded from Shark gallery and founder review).

Usage: uv run scripts/cluster_faces.py
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import fcluster, linkage

ROOT = Path(__file__).resolve().parent.parent
FACES = ROOT / "data" / "faces"
QC = ROOT / "data" / "qc"
META = ROOT / "data" / "external" / "shark_tank_us.csv"
OUT_CSV = ROOT / "annotations" / "shark_clusters.csv"

PITCH_DIST = 0.6   # cosine distance cut within a pitch (similarity >= 0.4)
GLOBAL_DIST = 0.5  # cosine distance cut between pitch-cluster centroids
MIN_SIZE = 5       # smaller pitch clusters are left unclustered (-1)
ROWS_PER_SHEET = 25
THUMBS = 10
SHARKS = {
    "barbara": "Barbara Corcoran", "mark": "Mark Cuban", "lori": "Lori Greiner",
    "robert": "Robert Herjavec", "daymond": "Daymond John", "kevin": "Kevin O Leary",
}
FIELDS = ["cluster_id", "n_faces", "n_pitches", "n_episodes", "suggested", "match", "label"]


def agglomerate(emb: np.ndarray, cut: float) -> np.ndarray:
    if len(emb) == 1:
        return np.array([1])
    return fcluster(linkage(emb, method="average", metric="cosine"), cut, criterion="distance")


def presence(pitches: list[int]) -> dict[str, set[int]]:
    """Map label -> set of pitch numbers where that Shark/guest sat on the panel.

    `Guest Name` is only filled on pitches where the guest invested, but guests sit on the
    panel for the whole episode, so a guest is counted as present for every pitch of it.
    """
    m = pd.read_csv(META)
    m = m[m["Pitch Number"].isin(pitches)]
    out = {k: set(m.loc[m[f"{v} Present"] == 1, "Pitch Number"]) for k, v in SHARKS.items()}
    ep = m["Season Number"].astype(str) + "_" + m["Episode Number"].astype(str)
    for name in m["Guest Name"].dropna().unique():
        eps = set(ep[m["Guest Name"] == name])
        out[f"guest_{name.split()[-1].lower()}"] = set(m.loc[ep.isin(eps), "Pitch Number"])
    return out


def loose_crop(r, size: int = 96) -> Image.Image:
    """Square crop around the bbox with margin (hair/glasses help humans recognise people)."""
    img = cv2.imread(str(ROOT / "data" / "frames" / r.episode_id / f"{r.frame_id}.jpg"))
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    half = 0.8 * max(r.x2 - r.x1, r.y2 - r.y1)
    h, w = img.shape[:2]
    x1, y1 = int(max(cx - half, 0)), int(max(cy - half, 0))
    x2, y2 = int(min(cx + half, w)), int(min(cy + half, h))
    crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop).resize((size, size))


def sample_spread(g: pd.DataFrame, n: int) -> pd.DataFrame:
    """Up to n faces, round-robin over pitches, largest faces first (deterministic)."""
    g = g.sort_values(["face_height_px", "face_id"], ascending=[False, True])
    g = g.assign(rank=g.groupby("dataset_pitch_number").cumcount())
    return g.sort_values(["rank", "dataset_pitch_number"]).head(n)


def render(stats: pd.DataFrame, faces: pd.DataFrame) -> list[Path]:
    T, label_w = 96, 230
    paths = []
    for s in range(0, len(stats), ROWS_PER_SHEET):
        chunk = stats.iloc[s:s + ROWS_PER_SHEET]
        sheet = Image.new("RGB", (label_w + THUMBS * T, len(chunk) * T), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk.itertuples()):
            y = i * T
            draw.text((6, y + 10), f"cluster {r.cluster_id}", fill="black")
            draw.text((6, y + 30), f"{r.n_faces} faces, {r.n_pitches} pitches, {r.n_episodes} eps",
                      fill="black")
            draw.text((6, y + 50), f"suggested: {r.suggested or '-'} ({r.match:.2f})", fill="blue")
            g = faces[faces.global_cluster == r.cluster_id]
            for k, f in enumerate(sample_spread(g, THUMBS).itertuples()):
                sheet.paste(loose_crop(f, T), (label_w + k * T, y))
            draw.line([(0, y + T - 1), (sheet.width, y + T - 1)], fill="grey")
        p = QC / f"shark_clusters_{s // ROWS_PER_SHEET + 1}.jpg"
        sheet.save(p, quality=88)
        paths.append(p)
    return paths


def main() -> None:
    if OUT_CSV.exists():
        with open(OUT_CSV) as f:
            if any(r.get("label") for r in csv.DictReader(f)):
                sys.exit(f"{OUT_CSV} already has labels; refusing to overwrite "
                         "(cluster ids would change). Move it aside to re-cluster.")

    faces = pd.read_parquet(FACES / "faces.parquet")
    emb = np.load(FACES / "embeddings.npy")
    good = np.flatnonzero(faces.good_quality.to_numpy())
    faces["pitch_cluster"] = -1

    # Stage 1: within each pitch
    centroids, members = [], []
    for pitch, idx in faces.iloc[good].groupby("dataset_pitch_number").indices.items():
        rows = good[idx]
        labels = agglomerate(emb[rows], PITCH_DIST)
        for lab in np.unique(labels):
            sel = rows[labels == lab]
            if len(sel) < MIN_SIZE:
                continue
            pc = len(centroids)
            faces.loc[sel, "pitch_cluster"] = pc
            c = emb[sel].mean(0)
            centroids.append(c / np.linalg.norm(c))
            members.append(len(sel))

    # Stage 2: across pitches
    glabels = agglomerate(np.stack(centroids), GLOBAL_DIST)
    pc_to_g = dict(enumerate(glabels))
    faces["global_cluster"] = faces.pitch_cluster.map(pc_to_g).fillna(-1).astype(int)
    faces[["face_id", "pitch_cluster", "global_cluster"]].to_parquet(
        FACES / "clusters.parquet", index=False)

    cl = faces[faces.global_cluster >= 0]
    stats = (cl.groupby("global_cluster")
               .agg(n_faces=("face_id", "size"), n_pitches=("dataset_pitch_number", "nunique"),
                    n_episodes=("episode_id", "nunique"))
               .reset_index().rename(columns={"global_cluster": "cluster_id"}))
    cand = stats[stats.n_pitches >= 2].sort_values(["n_faces", "cluster_id"],
                                                   ascending=[False, True])

    pres = presence(sorted(faces.dataset_pitch_number.unique()))
    sugg, score = [], []
    for cid in cand.cluster_id:
        ps = set(cl.loc[cl.global_cluster == cid, "dataset_pitch_number"])
        jac = {k: len(ps & v) / len(ps | v) for k, v in pres.items()}
        j = max(jac.values())
        tied = sorted(k for k, v in jac.items() if v == j)  # e.g. Mark and Kevin: always present
        sugg.append("|".join(tied) if j >= 0.3 else "")
        score.append(j)
    cand = cand.assign(suggested=sugg, match=score, label="")
    sheets = render(cand, cl)
    cand[FIELDS].round({"match": 2}).to_csv(OUT_CSV, index=False, lineterminator="\n")

    n_good = len(good)
    print(f"{n_good} good faces -> {len(centroids)} pitch clusters "
          f"({faces.pitch_cluster.ge(0).sum() / n_good:.0%} of good faces clustered) "
          f"-> {len(stats)} global clusters")
    print(f"Shark candidates (>= 2 pitches): {len(cand)} clusters, "
          f"{cand.n_faces.sum()} faces ({cand.n_faces.sum() / n_good:.0%} of good faces)")
    print(cand.head(20).to_string(index=False))
    print("Sheets:", *sheets, sep="\n  ")
    print(f"Fill `label` in {OUT_CSV}")


if __name__ == "__main__":
    main()
