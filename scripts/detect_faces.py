"""Step 3: detect faces and compute ArcFace embeddings on every extracted frame.

Uses InsightFace `buffalo_l` (SCRFD-10G detector + ArcFace R100 recognition), CPU provider
(deterministic; CoreML was no faster). Licence: InsightFace pretrained models are for
non-commercial research use only.

Outputs (git-ignored):
  data/faces/_episodes/<episode_id>.parquet / .npy   per-episode cache (delete to redo)
  data/faces/faces.parquet                           one row per detected face
  data/faces/embeddings.npy                          float32 (n_faces, 512), L2-normalised,
                                                     row i <-> faces.parquet row i
  data/qc/face_quality.jpg                           sample faces binned by height / blur

Quality is flagged, never filtered: too_small, blurry, low_score (thresholds below; chosen
by inspecting data/qc/face_quality.jpg — record final values in EXECUTION_PLAN.md).
Re-running only re-flags and re-merges unless an episode cache is missing.

Usage: uv run scripts/detect_faces.py [--episode S04E01 ...] [--threads 4]
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
FRAMES_MANIFEST = ROOT / "data" / "frames" / "frames.parquet"
OUT = ROOT / "data" / "faces"
CACHE = OUT / "_episodes"
QC = ROOT / "data" / "qc"

DET_SIZE = (640, 640)
DET_THRESH = 0.5  # detector minimum; weaker faces are kept but flagged low_score

# Quality flag thresholds, set 3 Nov 2026 from data/qc/face_quality.jpg (S04E01):
# faces >= 60 px are readable; the Laplacian blur score mostly tracks darkness/background,
# not focus (large faces with blur < 20 are dark but sharp), so it is only a safety net;
# det_score < 0.7 is almost entirely out-of-focus or background faces.
MIN_FACE_HEIGHT_PX = 60
MIN_BLUR = 10.0  # Laplacian variance of the aligned 112x112 grey crop
MIN_DET_SCORE = 0.7


def make_app(threads: int | None = None):
    import onnxruntime
    from insightface.app import FaceAnalysis

    kwargs = {}
    if threads:  # cap CPU use (cooler laptop); results are identical, only slower
        so = onnxruntime.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        kwargs["sess_options"] = so
        cv2.setNumThreads(1)
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"], **kwargs)
    app.prepare(ctx_id=-1, det_size=DET_SIZE, det_thresh=DET_THRESH)
    return app


def aligned_crop(img: np.ndarray, kps: np.ndarray) -> np.ndarray:
    from insightface.utils import face_align

    return face_align.norm_crop(img, landmark=kps, image_size=112)


def process_episode(app, frames: pd.DataFrame, ep: str) -> None:
    records, embs = [], []
    t0 = time.time()
    for n, fr in enumerate(frames.itertuples(), 1):
        img = cv2.imread(str(ROOT / fr.path))
        if img is None:
            sys.exit(f"Cannot read {fr.path}")
        faces = sorted(app.get(img), key=lambda f: f.bbox[0])  # left to right
        for k, f in enumerate(faces):
            x1, y1, x2, y2 = (float(v) for v in f.bbox)
            crop = aligned_crop(img, f.kps)
            blur = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            rec = {
                "face_id": f"{fr.frame_id}_f{k}",
                "frame_id": fr.frame_id,
                "episode_id": ep,
                "dataset_pitch_number": fr.dataset_pitch_number,
                "t_episode": fr.t_episode,
                "window": fr.window,
                "shot_id": fr.shot_id,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "det_score": float(f.det_score),
                "face_height_px": y2 - y1,
                "blur": float(blur),
                "n_faces_in_frame": len(faces),
            }
            for i, (lx, ly) in enumerate(f.kps):
                rec[f"lm{i}_x"], rec[f"lm{i}_y"] = float(lx), float(ly)
            records.append(rec)
            embs.append(f.normed_embedding.astype(np.float32))
        if n % 500 == 0:
            print(f"  {ep}: {n}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(records)
    emb = np.stack(embs) if embs else np.zeros((0, 512), np.float32)
    np.save(CACHE / f"{ep}.npy", emb)
    df.to_parquet(CACHE / f"{ep}.tmp.parquet", index=False)
    (CACHE / f"{ep}.tmp.parquet").rename(CACHE / f"{ep}.parquet")  # parquet last = complete


def merge(episodes: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    dfs = [pd.read_parquet(CACHE / f"{ep}.parquet") for ep in episodes]
    embs = [np.load(CACHE / f"{ep}.npy") for ep in episodes]
    df = pd.concat(dfs, ignore_index=True)
    emb = np.concatenate(embs)
    assert len(df) == len(emb)
    df["too_small"] = df.face_height_px < MIN_FACE_HEIGHT_PX
    df["blurry"] = df.blur < MIN_BLUR
    df["low_score"] = df.det_score < MIN_DET_SCORE
    df["good_quality"] = ~(df.too_small | df.blurry | df.low_score)
    df.to_parquet(OUT / "faces.parquet", index=False)
    np.save(OUT / "embeddings.npy", emb)
    return df, emb


def quality_sheet(df: pd.DataFrame, thumb: int = 64) -> Path:
    """Rows: face-height bins; columns: blur bins; 8 random faces per cell (seeded)."""
    h_bins = [0, 40, 55, 70, 90, 120, 1e9]
    b_bins = [0, 30, 60, 100, 200, 1e9]
    df = df.assign(hb=pd.cut(df.face_height_px, h_bins), bb=pd.cut(df.blur, b_bins))
    label_w, head_h, gap = 110, 16, 10
    cell_w, cell_h = 4 * thumb + gap, 2 * thumb + gap
    hcats, bcats = df.hb.cat.categories, df.bb.cat.categories
    sheet = Image.new("RGB", (label_w + len(bcats) * cell_w, head_h + len(hcats) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for j, bb in enumerate(bcats):
        draw.text((label_w + j * cell_w, 2), f"blur {bb}", fill="black")
    for i, hb in enumerate(hcats):
        y0 = head_h + i * cell_h
        draw.text((4, y0 + 4), f"height {hb}", fill="black")
        for j, bb in enumerate(bcats):
            cell = df[(df.hb == hb) & (df.bb == bb)]
            for k, r in enumerate(cell.sample(min(8, len(cell)), random_state=0).itertuples()):
                img = cv2.imread(str(ROOT / "data" / "frames" / r.episode_id / f"{r.frame_id}.jpg"))
                kps = np.array([[getattr(r, f"lm{q}_x"), getattr(r, f"lm{q}_y")] for q in range(5)])
                crop = cv2.cvtColor(aligned_crop(img, kps), cv2.COLOR_BGR2RGB)
                x = label_w + j * cell_w + (k % 4) * thumb
                y = y0 + (k // 4) * thumb
                sheet.paste(Image.fromarray(crop).resize((thumb, thumb)), (x, y))
    out = QC / "face_quality.jpg"
    sheet.save(out, quality=90)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", nargs="*", help="only these episode_ids")
    ap.add_argument("--threads", type=int, help="max CPU threads (default: all cores)")
    args = ap.parse_args()

    frames = pd.read_parquet(FRAMES_MANIFEST).sort_values(["episode_id", "t_episode"])
    episodes = sorted(frames.episode_id.unique())
    todo = [e for e in episodes if (not args.episode or e in args.episode)
            and not (CACHE / f"{e}.parquet").exists()]
    CACHE.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)

    if todo:
        app = make_app(args.threads)
        for i, ep in enumerate(todo, 1):
            t = time.time()
            process_episode(app, frames[frames.episode_id == ep], ep)
            print(f"[{i}/{len(todo)}] {ep} done in {time.time() - t:.0f} s", flush=True)

    done = [e for e in episodes if (CACHE / f"{e}.parquet").exists()]
    df, emb = merge(done)
    sheet = quality_sheet(df)

    n_frames = frames[frames.episode_id.isin(done)]
    with_face = df.frame_id.nunique()
    print(f"\n{len(done)}/{len(episodes)} episodes; {len(df)} faces in {with_face}/"
          f"{len(n_frames)} frames ({with_face / len(n_frames):.0%} with >=1 face)")
    print(f"Flags: too_small {df.too_small.mean():.0%}, blurry {df.blurry.mean():.0%}, "
          f"low_score {df.low_score.mean():.0%}; good_quality {df.good_quality.mean():.0%}")
    print("face_height_px quantiles:",
          df.face_height_px.quantile([.05, .25, .5, .75, .95]).round(0).tolist())
    print("blur quantiles:", df.blur.quantile([.05, .25, .5, .75, .95]).round(0).tolist())
    print(f"Outputs: {OUT / 'faces.parquet'}, {OUT / 'embeddings.npy'}\nQC sheet: {sheet}")


if __name__ == "__main__":
    main()
