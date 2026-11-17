"""Encode every face crop with CLIP and save the image features (task B1).

CLIP turns each image into a list of numbers (a "feature vector") that describes what is in it.
We compute these ONCE and save them, so zero-shot CLIP and Tip-Adapter (task B2) can reuse
them instantly instead of running CLIP again every time.

Two CLIP models, both the original OpenAI weights:
    RN50      -> 1024 numbers per face (Tip-Adapter's default backbone)
    ViT-B-16  ->  512 numbers per face

Output, for each model:
    data/features/clip_<model>.npy        one row per crop (features, length 1)
    data/features/clip_<model>_index.csv  which face_id is on which row

Usage (from the repository root):
    uv run scripts/clip_features.py --limit 5     # quick test on 5 crops
    uv run scripts/clip_features.py               # every crop in data/crops
"""
import argparse
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent  # the repository folder
CROPS_DIR = ROOT / "data" / "crops"
OUT_DIR = ROOT / "data" / "features"

MODELS = ["RN50", "ViT-B-16"]  # open_clip names; both with pretrained="openai"


def load_model(model_name: str, device: str):
    """Build one CLIP model with the original OpenAI weights."""
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained="openai",
        force_quick_gelu=True,  # OpenAI weights need QuickGELU
    )
    model = model.to(device)
    model.eval()  # prediction mode, not training mode
    return model, preprocess


def encode(model_name: str, paths: list[Path], device: str, batch_size: int) -> np.ndarray:
    """Run one CLIP model on all crops and return a (number of crops x feature size) array."""
    model, preprocess = load_model(model_name, device)

    chunks = []
    with torch.no_grad():  # no training, so no gradients needed (faster, less memory)
        for i in range(0, len(paths), batch_size):
            batch = paths[i : i + batch_size]
            # preprocess = CLIP's own resize to 224 px + colour normalisation
            x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in batch]).to(device)
            f = model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)  # length 1, so similarity = simple dot product
            chunks.append(f.cpu().numpy().astype(np.float32))
            print(f"  {model_name}: {min(i + batch_size, len(paths))}/{len(paths)}", end="\r")
    print()
    return np.concatenate(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N crops (testing)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(CROPS_DIR.rglob("*.jpg"))[: args.limit]
    print(f"{len(paths)} crops, running on {device}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    index = pd.DataFrame(
        {
            "row": range(len(paths)),
            "face_id": [p.stem for p in paths],
            "path": [p.relative_to(ROOT).as_posix() for p in paths],
        }
    )

    for name in args.models:
        feats = encode(name, paths, device, args.batch_size)
        np.save(OUT_DIR / f"clip_{name}.npy", feats)
        index.to_csv(OUT_DIR / f"clip_{name}_index.csv", index=False)
        print(
            f"Saved {feats.shape[0]} crops x {feats.shape[1]} numbers to "
            f"{(OUT_DIR / f'clip_{name}.npy').relative_to(ROOT)}"
        )


if __name__ == "__main__":
    main()