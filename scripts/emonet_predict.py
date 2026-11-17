"""Run EmoNet (8 classes, pretrained on AffectNet) on face crops and save its probabilities.

EmoNet is NOT trained by us: it already learned expressions from AffectNet.
We only feed it our crops and record how likely it thinks each of its 8 classes is.

Usage (from the repository root):
    uv run scripts/emonet_predict.py --limit 5     # quick test on 5 crops
    uv run scripts/emonet_predict.py               # every crop in data/crops
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

# ---- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent  # the repository folder
EMONET_DIR = ROOT / "data" / "external" / "emonet_src" / "emonet"
WEIGHTS = EMONET_DIR / "pretrained" / "emonet_8.pth"  # the 8-class model
CROPS_DIR = ROOT / "data" / "crops"
OUT = ROOT / "data" / "predictions" / "emonet_8.csv"

# EmoNet's 8 classes, in the order the model outputs them (from the EmoNet README).
CLASSES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"]

# Our crops are 1.5x the face box. EmoNet was trained on tight faces, so we cut out
# the centre 1/1.5 of each crop (same rule as make_crops.tight_box in the plan).
CROP_SCALE = 1.5
EMONET_SIZE = 256  # EmoNet expects 256x256 images

sys.path.insert(0, str(EMONET_DIR))  # lets Python find the downloaded EmoNet code
from emonet.models import EmoNet  # noqa: E402


def load_model(device: str) -> torch.nn.Module:
    """Build EmoNet and load the pretrained weights."""
    net = EmoNet(n_expression=8)
    state = torch.load(WEIGHTS, map_location="cpu")
    # The weights were saved from a multi-GPU setup, which adds "module." to every name.
    state = {k.replace("module.", ""): v for k, v in state.items()}
    net.load_state_dict(state)
    net = net.to(device)
    net.eval()  # prediction mode, not training mode (EmoNet's eval() returns nothing, so no chaining)
    return net

def prepare(path: Path , crop_scale: float =CROP_SCALE) -> torch.Tensor:
    """Open one crop, cut out the tight face, resize to 256 px, scale pixels to [0, 1]."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    m = w * (1 - 1 / crop_scale) / 2  # margin to cut on every side
    img = img.crop((round(m), round(m), round(w - m), round(h - m)))
    img = img.resize((EMONET_SIZE, EMONET_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0  # height x width x 3, values 0-1
    return torch.from_numpy(x).permute(2, 0, 1)  # -> 3 x height x width (PyTorch order)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N crops (testing)")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(CROPS_DIR.rglob("*.jpg"))[: args.limit]
    print(f"{len(paths)} crops, running on {device}")

    net = load_model(device)
    rows = []
    with torch.no_grad():  # no training, so no gradients needed (faster, less memory)
        for i in range(0, len(paths), args.batch_size):
            batch_paths = paths[i : i + args.batch_size]
            x = torch.stack([prepare(p) for p in batch_paths]).to(device)
            logits = net(x)["expression"]  # raw scores, one per class
            probs = torch.softmax(logits, dim=1).cpu().numpy()  # -> probabilities summing to 1
            for p, pr in zip(batch_paths, probs):
                row = {"face_id": p.stem, "path": p.relative_to(ROOT).as_posix()}
                row.update({f"p_{c}": float(v) for c, v in zip(CLASSES, pr)})
                row["top_class"] = CLASSES[int(pr.argmax())]
                rows.append(row)
            print(f"  {min(i + args.batch_size, len(paths))}/{len(paths)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows to {OUT.relative_to(ROOT)}")
    print(df[["face_id", "top_class"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()