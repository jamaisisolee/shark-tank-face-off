"""Step 5.1: one face crop per founder face, used by annotators AND all models.

Crop: square, centred on the detector box, side = SCALE x the longer box side, saved at SIZE px
(JPEG q95). Parts outside the frame are padded black so the geometry is identical for every crop.
  - Annotators and CLIP see the whole crop (CLIP resizes it to 224).
  - EmoNet expects a tight face box: take the centre 1/SCALE of the crop (see tight_box()).

Outputs:
  data/crops/<episode_id>/<face_id>.jpg
  data/crops/crops.parquet    face_id, founder_id, path (relative to repo root), crop_px_per_box

Re-runnable; existing crops are skipped (use --force to redo all).
Usage: uv run scripts/make_crops.py [--force]
"""

import sys

import cv2
import numpy as np
import pandas as pd

from cluster_faces import ROOT

FACES = ROOT / "data" / "faces"
CROPS = ROOT / "data" / "crops"
SCALE = 1.5
SIZE = 320


def tight_box(size: int = SIZE) -> tuple[int, int, int, int]:
    """Pixel box (x1, y1, x2, y2) of the original detector box inside a saved crop."""
    m = size * (1 - 1 / SCALE) / 2
    return int(round(m)), int(round(m)), int(round(size - m)), int(round(size - m))


def crop_face(img: np.ndarray, r) -> np.ndarray:
    cx, cy = (r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2
    half = SCALE * max(r.x2 - r.x1, r.y2 - r.y1) / 2
    # affine map: square [cx-half, cx+half] -> [0, SIZE], black border outside the frame
    s = SIZE / (2 * half)
    M = np.array([[s, 0, -(cx - half) * s], [0, s, -(cy - half) * s]], dtype=np.float32)
    return cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def main() -> None:
    force = "--force" in sys.argv
    ff = pd.read_parquet(FACES / "founder_faces.parquet")
    faces = pd.read_parquet(FACES / "faces.parquet").set_index("face_id")
    d = ff[["face_id", "founder_id"]].join(
        faces[["frame_id", "episode_id", "x1", "y1", "x2", "y2"]], on="face_id")
    d["path"] = "data/crops/" + d.episode_id + "/" + d.face_id + ".jpg"
    d["crop_px_per_box"] = SIZE / (SCALE * np.maximum(d.x2 - d.x1, d.y2 - d.y1))
    todo = d if force else d[[not (ROOT / p).exists() for p in d.path]]
    print(f"{len(d)} founder faces, {len(todo)} crops to make")
    for (ep, frame), g in todo.groupby(["episode_id", "frame_id"], sort=True):
        img = cv2.imread(str(ROOT / "data" / "frames" / ep / f"{frame}.jpg"))
        (CROPS / ep).mkdir(parents=True, exist_ok=True)
        for r in g.itertuples():
            cv2.imwrite(str(ROOT / r.path), crop_face(img, r), [cv2.IMWRITE_JPEG_QUALITY, 95])
    d[["face_id", "founder_id", "path", "crop_px_per_box"]].to_parquet(CROPS / "crops.parquet", index=False)
    print(f"Upscaled crops (source face smaller than the crop): {(d.crop_px_per_box > 1).mean():.0%}")
    print(f"Wrote {CROPS / 'crops.parquet'}")


if __name__ == "__main__":
    main()
