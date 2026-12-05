"""Score good founder crops with HSEmotion for Round 2 sampling.

The downloaded enet_b0_8_best_vgaf.onnx belongs in data/external/ (git-ignored).
These scores select crops only; they are never human labels or benchmark predictions.
Run: nice -n 10 .venv/bin/python scripts/score_round2.py
"""

from pathlib import Path
import argparse

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["angry", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprised"]


def preprocess(path: str, size: int) -> np.ndarray:
    img = cv2.imread(str(ROOT / path))
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    # ImageNet mean/SD normalisation, as the HSEmotion models expect; channels first for ONNX.
    img = (img - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return img.transpose(2, 0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--model", choices=["enet_b0_8_best_vgaf", "enet_b2_8", "enet_b0_8_best_afew"], default="enet_b0_8_best_vgaf")
    a = ap.parse_args()
    model = ROOT / "data/external" / f"{a.model}.onnx"
    out_name = {"enet_b0_8_best_vgaf": "round2_scores.parquet",
                "enet_b2_8": "enet_b2_8_scores.parquet",
                "enet_b0_8_best_afew": "enet_b0_8_best_afew_scores.parquet"}[a.model]
    out_path = ROOT / "data/faces" / out_name
    size = 224 if "_b0_" in a.model else 260   # input size of each network
    if not model.exists():
        raise SystemExit(f"Missing {model}")
    ff = pd.read_parquet(ROOT / "data/faces/founder_faces.parquet")
    crops = pd.read_parquet(ROOT / "data/crops/crops.parquet")[["face_id", "path"]]
    d = ff.loc[ff.good_quality, ["face_id"]].merge(crops, on="face_id", validate="one_to_one")
    if out_path.exists():
        old = pd.read_parquet(out_path)
        if set(old.face_id) == set(d.face_id) and len(old) == len(d):   # skip if already complete
            print(f"Already scored all {len(d)} crops: {out_path}")
            return
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = a.threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
    chunks = []
    for start in range(0, len(d), a.batch_size):
        part = d.iloc[start:start + a.batch_size]
        x = np.stack([preprocess(p, size) for p in part.path])
        logits = session.run(None, {"input": x})[0]
        # Softmax over the 8 classes (max subtracted for numerical stability).
        z = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(z)
        probs = exp / exp.sum(axis=1, keepdims=True)
        chunks.append(pd.DataFrame({"face_id": part.face_id.to_numpy(),
                                    **{c: probs[:, j] for j, c in enumerate(CLASSES)}}))
        if start % (a.batch_size * 50) == 0:
            print(f"Scored {min(start + a.batch_size, len(d))}/{len(d)}", flush=True)
    out = pd.concat(chunks, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"Wrote {len(out)} scores to {out_path}")


if __name__ == "__main__":
    main()
