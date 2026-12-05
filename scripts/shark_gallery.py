"""Build a Shark gallery from the labelled clusters and flag Shark faces everywhere.

Gallery: for each labelled Shark/guest cluster in annotations/shark_clusters.csv, the mean
ArcFace embedding of its *core* faces (cosine similarity >= CORE_SIM to the cluster mean),
so a few stray faces cannot distort it. Clusters labelled ignore / not_shark / mixed are skipped.

Every face (all quality levels) is compared only with the Sharks on that pitch's panel
(metadata presence; guests per episode). shark_sim = best similarity:
  >= SHARK_SIM            -> shark_status "shark"
  UNCERTAIN_SIM..SHARK_SIM -> "uncertain"  (excluded from founder data to be safe)
  <  UNCERTAIN_SIM        -> "not_shark"
Thresholds set 4 Nov 2026 from a borderline sheet: Shark-cluster faces 1st percentile 0.51;
faces in other clusters 99th percentile 0.21; unclustered 0.25-0.35 faces were mostly blurry
or turned Sharks, 0.15-0.20 mostly founders.

Also checks each pitch for a founder possibly absorbed into a Shark cluster: the number of
remaining (non-Shark) person clusters with >= MIN_PERSON_FACES good faces is compared with
n_founders in annotations/pitches.csv.

Outputs:
  data/faces/shark_gallery.npz     labels, gallery (n_sharks, 512)
  data/faces/identity.parquet      face_id, shark_label, shark_sim, shark_status
  data/qc/pitch_person_check.csv   per pitch: n_founders vs remaining person clusters

Usage: uv run scripts/shark_gallery.py
"""

import numpy as np
import pandas as pd

from cluster_faces import ROOT, presence

FACES = ROOT / "data" / "faces"
QC = ROOT / "data" / "qc"
LABELS = ROOT / "annotations" / "shark_clusters.csv"
PITCHES = ROOT / "annotations" / "pitches.csv"

CORE_SIM = 0.5
SHARK_SIM = 0.25
UNCERTAIN_SIM = 0.15
MIN_PERSON_FACES = 20
NON_SHARK = {"ignore", "not_shark", "mixed"}


def main() -> None:
    faces = pd.read_parquet(FACES / "faces.parquet").merge(
        pd.read_parquet(FACES / "clusters.parquet"), on="face_id", validate="1:1")
    emb = np.load(FACES / "embeddings.npy")
    lab = pd.read_csv(LABELS, dtype={"label": str}, keep_default_na=False)
    if (lab.label == "").any():
        raise SystemExit(f"Unlabelled rows in {LABELS}: {lab.loc[lab.label == '', 'cluster_id'].tolist()}")
    sharks = lab[~lab.label.isin(NON_SHARK)]

    # Gallery: one prototype per label (a Shark split over several clusters is pooled)
    names, gallery = [], []
    gc = faces.global_cluster.to_numpy()
    for name, grp in sharks.groupby("label", sort=True):
        idx = np.flatnonzero(np.isin(gc, grp.cluster_id))
        c = emb[idx].mean(0)
        c /= np.linalg.norm(c)
        # Keep only the "core" faces close to the cluster mean, so a few strays cannot shift it.
        core = idx[emb[idx] @ c >= CORE_SIM]
        g = emb[core].mean(0)
        names.append(name)
        gallery.append(g / np.linalg.norm(g))
        print(f"  {name:16s} {len(core):5d}/{len(idx)} core faces")
    gallery = np.stack(gallery)
    np.savez(FACES / "shark_gallery.npz", labels=np.array(names), gallery=gallery)

    # Compare each face only with the Sharks on its pitch's panel
    pres = presence(sorted(faces.dataset_pitch_number.unique()))
    on_panel = np.array([[p in pres[n] for n in names] for p in faces.dataset_pitch_number])
    sims = np.where(on_panel, emb @ gallery.T, -1.0)   # Sharks not on this panel can never match
    best = sims.argmax(1)
    faces["shark_sim"] = sims[np.arange(len(faces)), best]
    faces["shark_label"] = np.array(names)[best]
    # >= SHARK_SIM: Shark; between the two thresholds: uncertain (later excluded); below: not a Shark.
    faces["shark_status"] = np.select(
        [faces.shark_sim >= SHARK_SIM, faces.shark_sim >= UNCERTAIN_SIM],
        ["shark", "uncertain"], "not_shark")
    faces.loc[faces.shark_status == "not_shark", "shark_label"] = ""
    ignored = np.isin(gc, lab.loc[lab.label == "ignore", "cluster_id"])
    faces.loc[ignored, ["shark_status", "shark_label"]] = ["ignore", ""]
    faces[["face_id", "shark_label", "shark_sim", "shark_status"]].to_parquet(
        FACES / "identity.parquet", index=False)

    # Sanity: labelled Shark clusters should come out as Shark
    in_cluster = np.isin(gc, sharks.cluster_id)
    agree = (faces.loc[in_cluster, "shark_status"] == "shark").mean()

    # Per-pitch check for founders that may have been absorbed into a Shark cluster
    good = faces[faces.good_quality & (faces.shark_status == "not_shark") & (faces.pitch_cluster >= 0)]
    persons = (good.groupby(["dataset_pitch_number", "pitch_cluster"]).size()
                   .loc[lambda s: s >= MIN_PERSON_FACES]
                   .groupby("dataset_pitch_number").size().rename("person_clusters"))
    pitches = pd.read_csv(PITCHES)[["episode_id", "dataset_pitch_number", "company", "n_founders"]]
    check = pitches.merge(persons, on="dataset_pitch_number", how="left").fillna({"person_clusters": 0})
    check["person_clusters"] = check.person_clusters.astype(int)
    check["flag"] = np.where(check.person_clusters < check.n_founders, "too_few", "")
    check.to_csv(QC / "pitch_person_check.csv", index=False, lineterminator="\n")

    print(f"\nShark-cluster faces flagged shark: {agree:.2%}")
    print("All faces by status:", faces.shark_status.value_counts().to_dict())
    print("Good faces by status:", faces[faces.good_quality].shark_status.value_counts().to_dict())
    flagged = check[check.flag != ""]
    print(f"\nPitches with fewer person clusters (>= {MIN_PERSON_FACES} good faces) than founders: "
          f"{len(flagged)}/{len(check)}")
    if len(flagged):
        print(flagged.to_string(index=False))
    print(f"\nOutputs: {FACES / 'identity.parquet'}, {FACES / 'shark_gallery.npz'}, "
          f"{QC / 'pitch_person_check.csv'}")


if __name__ == "__main__":
    main()
