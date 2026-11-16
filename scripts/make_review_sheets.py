"""Create numbered 3x4 crop sheets for blinded visual annotation."""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    a = ap.parse_args()
    sample = pd.read_csv(ROOT / a.sample).sort_values("order")
    out = ROOT / "data/qc" / f"{Path(a.sample).stem}_sheets"
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    for i in range(0, len(sample), 12):
        sheet = Image.new("RGB", (960, 1400), "white")
        for j, row in enumerate(sample.iloc[i:i + 12].itertuples()):
            image = Image.open(ROOT / row.path).convert("RGB")
            image.thumbnail((320, 320))
            x, y = (j % 3) * 320, (j // 3) * 350
            sheet.paste(image, (x + (320 - image.width) // 2,
                                y + (320 - image.height) // 2))
            ImageDraw.Draw(sheet).text((x + 3, y + 322), str(row.order),
                                        fill="black", font=font)
        sheet.save(out / f"sheet_{i // 12 + 1:02d}.jpg", quality=87)
    print(f"Wrote {(len(sample) + 11) // 12} sheets to {out}")


if __name__ == "__main__":
    main()
