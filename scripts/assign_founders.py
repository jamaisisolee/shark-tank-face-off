"""Step 4.5: final founder face set from the reviewed annotations/founders.csv.

1. Validate founders.csv: every row checked; roles valid; founder numbers 1..n_founders per
   pitch with no gaps. Rows with role mixed/shark/ignore are reported and excluded.
2. Confirmed faces: good-quality, not_shark faces in founder clusters -> founder_id
   "<pitch>_<n>" (source "cluster").
3. Candidates: every other face of the same pitch that is not flagged shark/ignore and not in a
   cluster reviewed as someone else (other/shark/mixed/ignore). Each is compared with the
   centroids of all reviewed people of that pitch (founders and "other"); it is assigned to a
   founder only if that founder is the nearest person and similarity >= threshold. Thresholds
   are separate for good-quality and low-quality faces and are set from the borderline sheets.
   Candidate kinds:  A = good, unclustered;  B = good, shark_status "uncertain";
                     C = low quality (too small / blurry / low score; flagged, never deleted).
4. At most one face per founder per frame (cluster faces win, then highest similarity).

Outputs:
  data/qc/founder_borderline_good.jpg   candidate kinds A+B by similarity band (always made)
  data/qc/founder_borderline_low.jpg    candidate kind C by similarity band (always made)
  data/faces/founder_faces.parquet      face_id, founder_id, dataset_pitch_number, founder,
                                        source (cluster | A | B | C), sim, margin,
                                        good_quality, shark_status, window, shot_id, t_episode
  data/qc/founder_shots.csv             per founder: faces and distinct shots per window

The parquet is only written once GOOD_SIM / LOW_SIM are set (None = sheets only).

Usage: uv run scripts/assign_founders.py
"""

import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from cluster_faces import ROOT, loose_crop

FACES = ROOT / "data" / "faces"
QC = ROOT / "data" / "qc"
FOUNDERS = ROOT / "annotations" / "founders.csv"
PITCHES = ROOT / "annotations" / "pitches.csv"

GOOD_SIM = 0.30   # kinds A + B; set 4 Nov 2026 from founder_borderline_good.jpg (user)
LOW_SIM = 0.40    # kind C; set 4 Nov 2026 from founder_borderline_low.jpg (user)
BANDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
PAIRS_PER_ROW = 8
SEED = 0
ROLES = {"founder", "other", "shark", "mixed", "ignore"}


def load_founders(pitches: pd.DataFrame) -> pd.DataFrame:
    fo = pd.read_csv(FOUNDERS, dtype={"checked": str, "role": str}, keep_default_na=False)
    errors = []
    if (fo.checked.str.strip().str.lower() != "y").any():
        errors.append(f"unchecked rows: {fo.loc[fo.checked.str.strip().str.lower() != 'y', 'pitch_cluster'].tolist()}")
    if bad := set(fo.role) - ROLES:
        errors.append(f"unknown roles: {bad}")
    nf = pitches.set_index("dataset_pitch_number").n_founders
    for p, g in fo.groupby("dataset_pitch_number"):
        nums = sorted({int(x) for x in g.loc[g.role == "founder", "founder"]})
        if nums != list(range(1, nf[p] + 1)):
            errors.append(f"#{p}: founder numbers {nums}, n_founders {nf[p]}")
    if missing := set(pitches.dataset_pitch_number) - set(fo.dataset_pitch_number):
        errors.append(f"pitches without rows: {sorted(missing)}")
    if errors:
        sys.exit("founders.csv not ready:\n  " + "\n  ".join(errors))
    for role in ("mixed", "shark", "ignore"):
        if (fo.role == role).any():
            print(f"  note: {(fo.role == role).sum()} rows with role {role} (excluded)")
    fo["founder_id"] = np.where(fo.role == "founder",
                                fo.dataset_pitch_number.astype(str) + "_" + fo.founder.astype(str), "")
    return fo


def borderline_sheet(cand: pd.DataFrame, ref: dict, title: str, path) -> None:
    T, label_w, head = 80, 150, 30
    rows = list(zip(BANDS[:-1], BANDS[1:]))
    W = label_w + PAIRS_PER_ROW * (2 * T + 10)
    sheet = Image.new("RGB", (W, head + len(rows) * T), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 4), title, fill="black")
    draw.text((6, 16), "each pair: LEFT = candidate face, RIGHT = the founder it would be assigned to",
              fill="grey")
    rng = np.random.default_rng(SEED)
    for i, (lo, hi) in enumerate(rows):
        y = head + i * T
        band = cand[(cand.sim >= lo) & (cand.sim < hi)]
        draw.text((6, y + 10), f"sim {lo:.2f}-{hi:.2f}", fill="black")
        draw.text((6, y + 28), f"{len(band)} faces", fill="black")
        if len(band):
            pick = band.iloc[np.sort(rng.choice(len(band), min(PAIRS_PER_ROW, len(band)), replace=False))]
            for k, r in enumerate(pick.itertuples()):
                x = label_w + k * (2 * T + 10)
                sheet.paste(loose_crop(r, T), (x, y))
                sheet.paste(loose_crop(ref[r.founder_id], T), (x + T, y))
                draw.text((x + 3, y + 2), r.kind, fill="yellow")
        draw.line([(0, y + T - 1), (W, y + T - 1)], fill="grey")
    sheet.save(path, quality=88)


def main() -> None:
    pitches = pd.read_csv(PITCHES)
    fo = load_founders(pitches)
    faces = (pd.read_parquet(FACES / "faces.parquet")
               .merge(pd.read_parquet(FACES / "clusters.parquet"), on="face_id", validate="1:1")
               .merge(pd.read_parquet(FACES / "identity.parquet"), on="face_id", validate="1:1"))
    emb = np.load(FACES / "embeddings.npy")
    faces["row"] = np.arange(len(faces))
    faces = faces.merge(fo[["dataset_pitch_number", "pitch_cluster", "role", "founder_id"]],
                        on=["dataset_pitch_number", "pitch_cluster"], how="left")
    faces[["role", "founder_id"]] = faces[["role", "founder_id"]].fillna("")

    # 2. Confirmed founder faces (same filter as the review sheets)
    reviewed = faces.good_quality & (faces.shark_status == "not_shark") & (faces.role != "")
    conf = faces[reviewed & (faces.role == "founder")].copy()
    conf["source"], conf["kind"] = "cluster", "cluster"

    # Reviewed people of each pitch: founders (by founder_id) and each "other" cluster
    people = faces[reviewed & faces.role.isin(["founder", "other"])].copy()
    people["person"] = np.where(people.role == "founder", people.founder_id,
                                "other_" + people.pitch_cluster.astype(str))
    cents = {}
    for (p, person), g in people.groupby(["dataset_pitch_number", "person"]):
        c = emb[g.row].mean(0)
        cents.setdefault(p, {})[person] = c / np.linalg.norm(c)
    conf["sim"] = [emb[r] @ cents[p][f] for r, p, f in zip(conf.row, conf.dataset_pitch_number, conf.founder_id)]
    conf["margin"] = np.nan

    # Reference thumbnail per founder: the confirmed face closest to its centroid
    ref = {f: g.loc[g.sim.idxmax()] for f, g in conf.groupby("founder_id")}

    # 3. Candidates
    cand = faces[~reviewed & faces.shark_status.isin(["not_shark", "uncertain"])
                 & faces.role.isin(["", "founder"])].copy()
    # role "founder" here = good faces of a founder cluster flagged uncertain, or (never for
    # low-quality faces, which are unclustered) -> still compared like any candidate
    cand["kind"] = np.select([~cand.good_quality, cand.shark_status == "uncertain"], ["C", "B"], "A")
    cand["nearest"], cand["sim"], cand["margin"] = "", np.nan, np.nan
    for p, g in cand.groupby("dataset_pitch_number", sort=False):
        names = list(cents[p])
        S = emb[g.row] @ np.stack([cents[p][n] for n in names]).T
        order = np.argsort(-S, axis=1)
        i = np.arange(len(g))
        top = S[i, order[:, 0]]
        second = S[i, order[:, 1]] if S.shape[1] > 1 else np.full(len(g), np.nan)
        cand.loc[g.index, "nearest"] = np.array(names)[order[:, 0]]
        cand.loc[g.index, "sim"] = top
        cand.loc[g.index, "margin"] = top - second  # gap to the second-nearest person
    near_other = cand.nearest.str.startswith("other_")
    cand = cand[~near_other].copy()
    cand["founder_id"] = cand.nearest
    cand["source"] = cand.kind
    print(f"Confirmed founder faces: {len(conf)} ({conf.founder_id.nunique()} founders)")
    print(f"Candidates nearest a founder: {cand.kind.value_counts().sort_index().to_dict()}; "
          f"nearest an 'other' person (dropped): {int(near_other.sum())}")

    QC.mkdir(parents=True, exist_ok=True)
    good_c, low_c = cand[cand.kind != "C"], cand[cand.kind == "C"]
    borderline_sheet(good_c, ref, "Good-quality candidates (A = unclustered, B = uncertain-Shark flag)",
                     QC / "founder_borderline_good.jpg")
    borderline_sheet(low_c, ref, "Low-quality candidates (C = small / blurry / low detector score)",
                     QC / "founder_borderline_low.jpg")
    print(f"Sheets: {QC / 'founder_borderline_good.jpg'}, {QC / 'founder_borderline_low.jpg'}")
    for name, c in [("A+B", good_c), ("C", low_c)]:
        counts = pd.cut(c.sim, BANDS + [1.0], right=False).value_counts().sort_index()
        print(f"  {name} by sim band: " + ", ".join(f"{iv.left:.2f}+: {n}" for iv, n in counts.items()))

    if GOOD_SIM is None or LOW_SIM is None:
        print("\nGOOD_SIM / LOW_SIM not set yet -> look at the sheets, then set them and re-run.")
        return

    keep = cand[np.where(cand.good_quality, cand.sim >= GOOD_SIM, cand.sim >= LOW_SIM)]
    out = pd.concat([conf, keep])
    # 4. One face per founder per frame: cluster faces first, then highest similarity
    out["prio"] = (out.source != "cluster").astype(int)
    out = (out.sort_values(["prio", "sim"], ascending=[True, False])
              .drop_duplicates(["frame_id", "founder_id"]))
    out["founder"] = out.founder_id.str.split("_").str[1].astype(int)
    cols = ["face_id", "founder_id", "dataset_pitch_number", "founder", "source", "sim", "margin",
            "good_quality", "shark_status", "window", "shot_id", "t_episode"]
    out = out.sort_values(["dataset_pitch_number", "founder", "t_episode"])[cols]
    out.to_parquet(FACES / "founder_faces.parquet", index=False)

    # Per-founder summary
    out["shot"] = out.dataset_pitch_number.astype(str) + "_" + out.shot_id.astype(str)
    good = out[out.good_quality]
    summ = {}
    for name, d in [("all", out), ("good", good)]:
        for win, w in [("presentation", ["presentation"]), ("qa", ["qa"]),
                       ("pre_decision", ["presentation", "qa"]), ("post_decision", ["post_decision"])]:
            s = d[d.window.isin(w)].groupby("founder_id")
            summ[f"{name}_faces_{win}"] = s.size()
            summ[f"{name}_shots_{win}"] = s.shot.nunique()
    summ = pd.DataFrame(summ).reindex(sorted(ref)).fillna(0).astype(int)
    summ.index.name = "founder_id"
    summ.to_csv(QC / "founder_shots.csv", lineterminator="\n")

    print(f"\nWrote {FACES / 'founder_faces.parquet'}: {len(out)} faces, {out.founder_id.nunique()} founders")
    print("By source:", out.source.value_counts().to_dict())
    for name in ("good", "all"):
        for win in ("presentation", "pre_decision"):
            s = summ[f"{name}_shots_{win}"]
            print(f"  {name:4s} faces, {win:13s}: shots per founder median {s.median():.0f}, "
                  f"min {s.min()}, < 10: {(s < 10).sum()}")
    print(f"Summary: {QC / 'founder_shots.csv'}")


if __name__ == "__main__":
    main()
