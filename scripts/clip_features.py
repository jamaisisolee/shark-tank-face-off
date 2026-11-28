"""Encode every face crop with CLIP and save the image features (task B1).

CLIP turns each image into a list of numbers (a "feature vector") that describes what is in it.
We compute these ONCE and save them, so zero-shot CLIP and Tip-Adapter (task B2) can reuse
them instantly instead of running CLIP again every time.

Two CLIP models, both the original OpenAI weights:
    RN50      -> 1024 numbers per face (Tip-Adapter's default backbone)
    ViT-B-16  ->  512 numbers per face

Two crop views of the SAME faces (same face_id, same file names):
    face  -> data/crops/       square 1.5x the detected face box (face + a little context)
    wide  -> data/crops_wide/  3x the box, shifted down (head, shoulders, upper chest)

Output, for each model and view:
    data/features/clip_<model>_<view>.npy        one row per crop (features, length 1)
    data/features/clip_<model>_<view>_index.csv  which face_id is on which row

Saves as it goes: progress is written every 1024 crops to data/features/checkpoints/. If a run
is stopped, start the same command again and it continues where it stopped. Runs that are
already complete are skipped only when the crop contents still match.

Usage (from the repository root):
    uv run scripts/clip_features.py --limit 5               # quick test on 5 face crops
    uv run scripts/clip_features.py --view face             # every face crop, both models
    uv run scripts/clip_features.py --view wide             # every wide crop, both models
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent  # the repository folder
CROPS_DIRS = {
    "face": ROOT / "data" / "crops",
    "wide": ROOT / "data" / "crops_wide",
}
VIEWS = list(CROPS_DIRS)
OUT_DIR = ROOT / "data" / "features"

MODELS = ["RN50", "ViT-B-16"]  # open_clip names; both with pretrained="openai"
# Optional larger backbone, tried after the GATE (deviation, 20 Nov): only run when asked for
# with --models, so the default runs of every other script are unchanged.
EXTRA_MODELS = ["ViT-L-14"]


def pick_device() -> str:
    """Fastest available hardware: NVIDIA GPU (cuda), Apple-silicon GPU (mps), else the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


TTAS = ["none", "flip"]  # test-time augmentation: "flip" = average of the crop and its mirror


def crop_hashes(paths: list[Path]) -> list[str]:
    """Content identity for cache and checkpoint reuse."""
    hashes = []
    for path in paths:
        with path.open("rb") as crop:
            hashes.append(hashlib.file_digest(crop, "sha256").hexdigest())
    return hashes


def feature_files(model_name: str, view: str, tta: str = "none") -> tuple[Path, Path]:
    """Where the features and their index live for one model + view (+ augmentation)."""
    stem = f"clip_{model_name}_{view}" + ("" if tta == "none" else f"_{tta}")
    return OUT_DIR / f"{stem}.npy", OUT_DIR / f"{stem}_index.csv"


def load_features(model_name: str, view: str, tta: str = "none") -> tuple[np.ndarray, pd.Series]:
    """Saved features + a lookup face_id -> row number (made by this script)."""
    npy, idx = feature_files(model_name, view, tta)
    if not npy.exists():
        raise SystemExit(
            f"Missing {npy.relative_to(ROOT)}. Run first:\n"
            f"    uv run scripts/clip_features.py --view {view} --models {model_name} --tta {tta}"
        )
    row_of = pd.read_csv(idx).set_index("face_id")["row"]
    return np.load(npy), row_of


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


def encode(
    model_name: str,
    paths: list[Path],
    device: str,
    batch_size: int,
    checkpoint_dir: Path | None = None,
    save_every: int = 1024,
    tta: str = "none",
    hashes: list[str] | None = None,
) -> np.ndarray:
    """Run one CLIP model on all crops and return a (number of crops x feature size) array.

    Saves as it goes: every `save_every` crops, the finished part is written to
    `checkpoint_dir` as part_<first row>.npy. If the run is stopped and started again with
    the same crops, finished parts are loaded and only the missing crops are computed.
    """
    parts: dict[int, np.ndarray] = {}
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # Crop contents and part size must be identical, otherwise old parts belong to another run.
        hashes = hashes if hashes is not None else crop_hashes(paths)
        crop_list = f"save_every={save_every}\n" + "\n".join(
            f"{p.as_posix()} {digest}" for p, digest in zip(paths, hashes)
        )
        list_file = checkpoint_dir / "crops.txt"
        for leftover in checkpoint_dir.glob("tmp_*.npy"):  # half-saved part from a crash
            leftover.unlink()
        if list_file.exists() and list_file.read_text() != crop_list:
            for old in checkpoint_dir.glob("part_*.npy"):
                old.unlink()
        list_file.write_text(crop_list)
        for f in checkpoint_dir.glob("part_*.npy"):
            parts[int(f.stem.split("_")[1])] = np.load(f)
    done = sum(len(a) for a in parts.values())

    # Progress bar: crops done, crops per second, time left (a live bar in Colab / Jupyter too)
    bar = tqdm(total=len(paths), initial=done, desc=model_name, unit="crop")
    if done:
        bar.write(f"  {model_name}: resuming, {done}/{len(paths)} crops already saved")
    if done < len(paths):
        model, preprocess = load_model(model_name, device)
        with torch.no_grad():  # no training, so no gradients needed (faster, less memory)
            for start in range(0, len(paths), save_every):
                if start in parts:
                    continue  # this part was saved in an earlier run
                chunk = []
                part_paths = paths[start : start + save_every]
                for i in range(0, len(part_paths), batch_size):
                    batch = part_paths[i : i + batch_size]
                    # preprocess = CLIP's own resize to 224 px + colour normalisation
                    images = [Image.open(p).convert("RGB") for p in batch]
                    x = torch.stack([preprocess(im) for im in images])
                    f = model.encode_image(x.to(device)).float()
                    f = f / f.norm(dim=-1, keepdim=True)  # length 1: similarity = dot product
                    if tta == "flip":  # also encode the mirror image and average the two
                        flipped = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in images]
                        fm = model.encode_image(torch.stack([preprocess(im) for im in flipped]).to(device)).float()
                        f = f + fm / fm.norm(dim=-1, keepdim=True)
                        f = f / f.norm(dim=-1, keepdim=True)
                    chunk.append(f.cpu().numpy().astype(np.float32))
                    bar.update(len(batch))
                parts[start] = np.concatenate(chunk)
                if checkpoint_dir is not None:
                    tmp = checkpoint_dir / f"tmp_{start:06d}.npy"
                    np.save(tmp, parts[start])  # write, then rename: never a half-written part
                    tmp.replace(checkpoint_dir / f"part_{start:06d}.npy")
    bar.close()
    feats = np.concatenate([parts[s] for s in sorted(parts)])
    if len(feats) != len(paths):  # every crop exactly once, in order
        raise RuntimeError(f"{len(feats)} feature rows for {len(paths)} crops - delete {checkpoint_dir}")
    return feats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", choices=VIEWS, default="face", help="which crops to encode")
    parser.add_argument("--limit", type=int, default=None, help="only the first N crops (testing)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS + EXTRA_MODELS)
    parser.add_argument(
        "--save-every", type=int, default=1024, help="save progress every N crops (resume point)"
    )
    parser.add_argument("--tta", choices=TTAS, default="none", help="flip = average with mirror image")
    args = parser.parse_args()

    device = pick_device()
    crops_dir = CROPS_DIRS[args.view]
    paths = sorted(crops_dir.rglob("*.jpg"))[: args.limit]
    if not paths:
        raise SystemExit(f"No .jpg crops found in {crops_dir}")
    print(f"{len(paths)} {args.view} crops, running on {device}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hashes = crop_hashes(paths)
    index = pd.DataFrame(
        {
            "row": range(len(paths)),
            "face_id": [p.stem for p in paths],
            "path": [p.relative_to(ROOT).as_posix() for p in paths],
            "sha256": hashes,
        }
    )

    for name in args.models:
        npy, idx = feature_files(name, args.view, args.tta)
        if npy.exists() and idx.exists():
            saved = pd.read_csv(idx)
            if set(index.columns) <= set(saved.columns) and saved[index.columns].equals(index):
                print(f"{npy.relative_to(ROOT)} already complete for these crops, skipping")
                continue
        ckpt = OUT_DIR / "checkpoints" / npy.stem
        feats = encode(name, paths, device, args.batch_size, ckpt, args.save_every, args.tta, hashes)
        np.save(npy, feats)
        index.to_csv(idx, index=False)
        # Finished: the parts are no longer needed (ignore errors, e.g. OneDrive locking a file).
        shutil.rmtree(ckpt, ignore_errors=True)
        print(f"Saved {feats.shape[0]} crops x {feats.shape[1]} numbers to {npy.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
