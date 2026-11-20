"""Run EmoNet (8 classes, pretrained on AffectNet) on face crops and save its probabilities.

EmoNet is NOT trained by us: it already learned expressions from AffectNet.
We only feed it our crops and record how likely it thinks each of its 8 classes is.

Usage (from the repository root):
    uv run scripts/emonet_predict.py --limit 5     # quick test on 5 crops
    uv run scripts/emonet_predict.py               # every crop in data/crops
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm.auto import tqdm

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


def pick_device() -> str:
    """Fastest available hardware: NVIDIA GPU (cuda), Apple-silicon GPU (mps), else the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def predict_rows(
    net, batch_paths: list[Path], device: str, crop_scale: float, tta: str = "none"
) -> list[dict]:
    """EmoNet's 8 probabilities for a list of crops, one dict per crop.
    tta = "flip": average the probabilities of the crop and its mirror image."""
    x = torch.stack([prepare(p, crop_scale) for p in batch_paths]).to(device)
    probs = torch.softmax(net(x)["expression"], dim=1)  # -> probabilities summing to 1
    if tta == "flip":
        mirrored = torch.flip(x, dims=[3])  # flip left-right (dimension 3 = image width)
        probs = (probs + torch.softmax(net(mirrored)["expression"], dim=1)) / 2
    probs = probs.cpu().numpy()
    rows = []
    for p, pr in zip(batch_paths, probs):
        row = {"face_id": p.stem, "path": p.relative_to(ROOT).as_posix(), "crop_scale": crop_scale}
        row.update({f"p_{c}": float(v) for c, v in zip(CLASSES, pr)})
        row["top_class"] = CLASSES[int(pr.argmax())]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N crops (testing)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--crop-scale", type=float, default=CROP_SCALE,
        help="how much of the crop EmoNet sees (1.5 = tight face box; see emonet_tune_crop.py)",
    )
    parser.add_argument(
        "--save-every", type=int, default=1024, help="save progress every N crops (resume point)"
    )
    parser.add_argument(
        "--tta", choices=["none", "flip"], default="none",
        help="flip = average with the mirror image (saved as emonet_8_flip.csv)",
    )
    args = parser.parse_args()
    out_file = OUT if args.tta == "none" else OUT.with_name(f"emonet_8_{args.tta}.csv")

    device = pick_device()
    paths = sorted(CROPS_DIR.rglob("*.jpg"))[: args.limit]
    print(f"{len(paths)} crops, crop scale {args.crop_scale}, running on {device}")

    # Saves as it goes: every --save-every crops a part file is written. If the run stops,
    # the same command continues where it stopped (parts from other settings are ignored).
    ckpt = OUT.parent / "checkpoints" / f"{out_file.stem}_scale{args.crop_scale}_every{args.save_every}"
    ckpt.mkdir(parents=True, exist_ok=True)
    for leftover in ckpt.glob("tmp_*.csv"):  # half-saved part from a crash
        leftover.unlink()
    crop_list = "\n".join(p.name for p in paths)
    list_file = ckpt / "crops.txt"
    if list_file.exists() and list_file.read_text() != crop_list:
        shutil.rmtree(ckpt)
        ckpt.mkdir(parents=True)
    list_file.write_text(crop_list)
    parts = {int(f.stem.split("_")[1]): pd.read_csv(f) for f in ckpt.glob("part_*.csv")}
    done = sum(len(d) for d in parts.values())

    bar = tqdm(total=len(paths), initial=done, desc="EmoNet", unit="crop")
    if done:
        bar.write(f"  resuming, {done}/{len(paths)} crops already saved")
    if done < len(paths):
        net = load_model(device)
        with torch.no_grad():  # no training, so no gradients needed (faster, less memory)
            for start in range(0, len(paths), args.save_every):
                if start in parts:
                    continue  # saved in an earlier run
                part_paths = paths[start : start + args.save_every]
                rows = []
                for i in range(0, len(part_paths), args.batch_size):
                    batch = part_paths[i : i + args.batch_size]
                    rows += predict_rows(net, batch, device, args.crop_scale, args.tta)
                    bar.update(len(batch))
                parts[start] = pd.DataFrame(rows)
                tmp = ckpt / f"tmp_{start:06d}.csv"
                parts[start].to_csv(tmp, index=False)  # write, then rename: never half-written
                tmp.replace(ckpt / f"part_{start:06d}.csv")
    bar.close()

    df = pd.concat([parts[s] for s in sorted(parts)], ignore_index=True)
    if df["face_id"].tolist() != [p.stem for p in paths]:  # every crop exactly once, in order
        raise RuntimeError(f"Parts do not match the crops - delete {ckpt} and rerun")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)
    shutil.rmtree(ckpt, ignore_errors=True)  # finished: parts no longer needed
    print(f"Saved {len(df)} rows to {out_file.relative_to(ROOT)}")
    print(df[["face_id", "top_class"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()