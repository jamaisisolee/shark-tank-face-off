"""Face crops per founder face (annotators + all models), plus an optional wider view.

Views (square, saved at SIZE px, JPEG q95; parts outside the frame are padded black so the
geometry is identical for every crop; m = longer side of the detector box):
  face  side = 1.5 m, centred on the face.  Annotators label ONLY this view.
        Annotators and CLIP see the whole crop (CLIP resizes it to 224);
        EmoNet takes the centre 1/1.5 (tight_box()).
  wide  side = 3.0 m, shifted down by 0.75 m: ~0.25 m above the head, ~1.75 face heights
        below the chin (head, shoulders, upper chest). Context test + EmotionCLIP.
        crops_wide.parquet also stores the subject box in crop pixels (face top down to the
        crop bottom, full width, clipped to the real frame): EmotionCLIP's subject mask.

Outputs:
  face: data/crops/<episode_id>/<face_id>.jpg       + data/crops/crops.parquet
  wide: data/crops_wide/<episode_id>/<face_id>.jpg  + data/crops_wide/crops_wide.parquet
  columns: face_id, founder_id, path (relative to repo root), crop_px_per_box
           (+ wide: sx1, sy1, sx2, sy2 = subject box in crop pixels)

Re-runnable; existing crops are skipped (use --force to redo all).
Usage: uv run scripts/make_crops.py [--view face|wide] [--force]
"""

import argparse

import cv2
import numpy as np
import pandas as pd

from cluster_faces import ROOT

FACES = ROOT / "data" / "faces"
SIZE = 320
VIEWS = {  # side (x m), downward shift of the centre (x m), output folder, table name
    "face": dict(scale=1.5, dy=0.0, dir="crops", table="crops.parquet"),
    "wide": dict(scale=3.0, dy=0.75, dir="crops_wide", table="crops_wide.parquet"),
}
SCALE = VIEWS["face"]["scale"]


def tight_box(size: int = SIZE) -> tuple[int, int, int, int]:
    """Pixel box (x1, y1, x2, y2) of the original detector box inside a saved FACE crop."""
    # The detector box is the central 1/SCALE of the crop, so the margin on each side is:
    m = size * (1 - 1 / SCALE) / 2
    return int(round(m)), int(round(m)), int(round(size - m)), int(round(size - m))


def crop_square(r, scale: float, dy: float) -> tuple[float, float, float]:
    """Top-left corner (in frame pixels) and side of the crop square for one face."""
    m = max(r.x2 - r.x1, r.y2 - r.y1)   # longer side of the detector box
    side = scale * m
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2 + dy * m
    return cx - side / 2, cy - side / 2, side


def crop_face(img: np.ndarray, r, scale: float = SCALE, dy: float = 0.0) -> np.ndarray:
    x0, y0, side = crop_square(r, scale, dy)
    s = SIZE / side  # affine map: square -> [0, SIZE], black border outside the frame
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], dtype=np.float32)
    return cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def subject_box(r, scale: float, dy: float, W: int, H: int) -> tuple[int, int, int, int]:
    """Subject box in crop pixels: from the face top down, full width, inside the frame."""
    x0, y0, side = crop_square(r, scale, dy)
    s = SIZE / side
    to = lambda v, o: int(round(min(max((v - o) * s, 0), SIZE)))   # frame coordinate -> crop pixel, clipped
    return to(0, x0), to(r.y1, y0), to(W, x0), to(H, y0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", choices=list(VIEWS), default="face")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    v = VIEWS[a.view]
    out = ROOT / "data" / v["dir"]

    ff = pd.read_parquet(FACES / "founder_faces.parquet")
    faces = pd.read_parquet(FACES / "faces.parquet").set_index("face_id")
    d = ff[["face_id", "founder_id"]].join(
        faces[["frame_id", "episode_id", "x1", "y1", "x2", "y2"]], on="face_id")
    d["path"] = f"data/{v['dir']}/" + d.episode_id + "/" + d.face_id + ".jpg"
    # Above 1 means the crop is upscaled (the face was smaller in the frame than in the crop).
    d["crop_px_per_box"] = SIZE / (v["scale"] * np.maximum(d.x2 - d.x1, d.y2 - d.y1))
    todo = d if a.force else d[[not (ROOT / p).exists() for p in d.path]]   # resume: skip existing crops
    print(f"[{a.view}] {len(d)} founder faces, {len(todo)} crops to make")
    # Read each frame once and cut out every founder face in it.
    for (ep, frame), g in todo.groupby(["episode_id", "frame_id"], sort=True):
        img = cv2.imread(str(ROOT / "data" / "frames" / ep / f"{frame}.jpg"))
        (out / ep).mkdir(parents=True, exist_ok=True)
        for r in g.itertuples():
            cv2.imwrite(str(ROOT / r.path), crop_face(img, r, v["scale"], v["dy"]),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

    cols = ["face_id", "founder_id", "path", "crop_px_per_box"]
    if a.view == "wide":
        # All frames share one resolution (720p), so one frame gives W and H for the subject boxes.
        r0 = d.iloc[0]
        H, W = cv2.imread(str(ROOT / "data" / "frames" / r0.episode_id / f"{r0.frame_id}.jpg")).shape[:2]
        d[["sx1", "sy1", "sx2", "sy2"]] = [subject_box(r, v["scale"], v["dy"], W, H) for r in d.itertuples()]
        cols += ["sx1", "sy1", "sx2", "sy2"]
    d[cols].to_parquet(out / v["table"], index=False)
    print(f"Upscaled crops (source smaller than the crop): {(d.crop_px_per_box > 1).mean():.0%}")
    print(f"Wrote {out / v['table']}")


if __name__ == "__main__":
    main()
