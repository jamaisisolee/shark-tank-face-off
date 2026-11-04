"""Build timestamped contact sheets for locating pitch boundaries.

One thumbnail every INTERVAL seconds, tiled COLS x ROWS per sheet.
Timestamps are approximate (+/- one frame of the sampled time); refine in VLC.

Usage: uv run scripts/contact_sheets.py [EPISODE_ID ...]
"""

import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_episodes"
OUT = ROOT / "data" / "contact_sheets"

INTERVAL = 10  # seconds between thumbnails
THUMB_W, THUMB_H = 320, 180
COLS, ROWS = 6, 10  # 60 thumbs = 10 min per sheet
FONT = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 22)


def hms(seconds: int) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}"


def extract_thumbs(video: Path, tmp: Path) -> list[Path]:
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-hwaccel", "videotoolbox",
            "-i", str(video),
            "-vf", f"fps=1/{INTERVAL}:round=near,scale={THUMB_W}:{THUMB_H}",
            "-q:v", "4",
            str(tmp / "%05d.jpg"),
        ],
        check=True,
    )
    return sorted(tmp.glob("*.jpg"))


def build_sheets(episode: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        thumbs = extract_thumbs(RAW / f"{episode}.mkv", Path(tmp))
        per_sheet = COLS * ROWS
        for sheet_idx in range(0, len(thumbs), per_sheet):
            sheet = Image.new("RGB", (COLS * THUMB_W, ROWS * THUMB_H), "black")
            draw = ImageDraw.Draw(sheet)
            for i, path in enumerate(thumbs[sheet_idx : sheet_idx + per_sheet]):
                x, y = (i % COLS) * THUMB_W, (i // COLS) * THUMB_H
                with Image.open(path) as im:
                    sheet.paste(im, (x, y))
                # ffmpeg numbers from 1; frame n is sampled at (n-1)*INTERVAL
                label = f"{episode} {hms((sheet_idx + i) * INTERVAL)}"
                box = draw.textbbox((x + 4, y + 4), label, font=FONT)
                draw.rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), fill="black")
                draw.text((x + 4, y + 4), label, font=FONT, fill="yellow")
            start = hms(sheet_idx * INTERVAL).replace(":", "-")
            sheet.save(OUT / f"{episode}_{sheet_idx // per_sheet + 1:02d}_{start}.jpg", quality=85)
        return len(thumbs)


def main() -> None:
    episodes = sys.argv[1:] or sorted(p.stem for p in RAW.glob("*.mkv"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for ep, n in zip(episodes, pool.map(build_sheets, episodes)):
            print(f"{ep}: {n} thumbnails")


if __name__ == "__main__":
    main()
