"""Step 2: extract 1 fps frames per pitch, detect shots, and write the frame manifest.

For each pitch in annotations/pitches.csv:
  * ffmpeg extracts one full-resolution JPEG per second from pitch_start to pitch_end
    (t = pitch_start, pitch_start + 1, ..., pitch_end - 1, in episode seconds);
  * PySceneDetect (AdaptiveDetector) finds shot cuts at full frame rate over the same segment;
  * every frame gets an analysis window and a shot_id.

Outputs (all under data/, git-ignored):
  data/frames/<episode_id>/<episode_id>_<pitch>_t<seconds:06d>.jpg
  data/frames/_shots/<pitch>.csv       per-pitch shot boundaries (cache; delete to redo)
  data/frames/frames.parquet           manifest
  data/qc/shot_stats.csv               per-pitch shot statistics
  data/qc/window_boundaries.jpg        first/last frame of each window for every pitch

Re-runnable: a pitch is skipped when its frame count and shot file are already complete.
Usage: uv run scripts/extract_frames.py [--workers 4] [--pitch 161 ...] [--force]
"""

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_episodes"
PITCHES = ROOT / "annotations" / "pitches.csv"
FRAMES = ROOT / "data" / "frames"
SHOTS = FRAMES / "_shots"
QC = ROOT / "data" / "qc"

WINDOWS = ["presentation", "qa", "post_decision"]
MIN_SHOT_LEN_S = 0.5
FRAME_OFFSET_S = 0.025


def to_seconds(hms: str) -> int:
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s


def load_pitches() -> list[dict]:
    with open(PITCHES) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for col in ("pitch_start", "presentation_end", "first_decision", "pitch_end"):
            r[col + "_s"] = to_seconds(r[col])
    return rows


def frame_path(ep: str, pitch: str, t: int) -> Path:
    return FRAMES / ep / f"{ep}_{pitch}_t{t:06d}.jpg"


def extract_frames(row: dict) -> None:
    """Write one JPEG per second into a temp dir, then rename to episode-time file names."""
    ep, pitch = row["episode_id"], row["dataset_pitch_number"]
    start, end = row["pitch_start_s"], row["pitch_end_s"]
    out_dir = FRAMES / ep
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{ep}_{pitch}_t*.jpg"):
        old.unlink()
    with tempfile.TemporaryDirectory(dir=FRAMES) as tmp:
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-nostdin",
                "-ss", str(start), "-i", str(RAW / f"{ep}.mkv"), "-t", str(end - start),
                # First decoded frame at or after each whole second. Not `fps=1`: its
                # rounding makes frame t show ~t+0.5 s, which misaligns frames with shot cuts.
                "-map", "0:v:0", "-vf", r"select='eq(n\,0)+gt(floor(t)\,floor(prev_t))'",
                "-fps_mode", "passthrough", "-q:v", "2",
                "-start_number", "0", f"{tmp}/%06d.jpg",
            ],
            check=True,
        )
        produced = sorted(Path(tmp).glob("*.jpg"))
        # fps=1 can emit one trailing frame at exactly t = end; keep [start, end).
        for k, p in enumerate(produced[: end - start]):
            p.rename(frame_path(ep, pitch, start + k))


def detect_shots(row: dict) -> pd.DataFrame:
    """Shot boundaries (episode seconds) over [pitch_start, pitch_end) at full frame rate."""
    from scenedetect import AdaptiveDetector, SceneManager, open_video

    ep = row["episode_id"]
    start, end = row["pitch_start_s"], row["pitch_end_s"]
    video = open_video(str(RAW / f"{ep}.mkv"))
    video.seek(float(start))
    sm = SceneManager()  # auto-downscales frames for speed
    sm.add_detector(AdaptiveDetector(min_scene_len=MIN_SHOT_LEN_S))
    sm.detect_scenes(video, end_time=float(end))
    scenes = [(s.seconds, e.seconds) for s, e in sm.get_scene_list()]
    if not scenes:  # no cut detected: whole segment is one shot
        scenes = [(float(start), float(end))]
    scenes[0] = (float(start), scenes[0][1])
    scenes[-1] = (scenes[-1][0], float(end))
    return pd.DataFrame(scenes, columns=["shot_start", "shot_end"])


def process_pitch(row: dict, force: bool) -> str:
    ep, pitch = row["episode_id"], row["dataset_pitch_number"]
    n_expected = row["pitch_end_s"] - row["pitch_start_s"]
    shot_file = SHOTS / f"{pitch}.csv"
    n_have = len(list((FRAMES / ep).glob(f"{ep}_{pitch}_t*.jpg")))
    did = []
    if force or n_have != n_expected:
        extract_frames(row)
        did.append("frames")
    if force or not shot_file.exists():
        shots = detect_shots(row)
        tmp = shot_file.with_suffix(".tmp")
        shots.to_csv(tmp, index=False)
        tmp.rename(shot_file)
        did.append("shots")
    return f"{ep} {pitch} {row['company']}: " + (" + ".join(did) if did else "cached")


def window_of(t: int, row: dict) -> str:
    if t < row["presentation_end_s"]:
        return "presentation"
    if t < row["first_decision_s"]:
        return "qa"
    return "post_decision"


def build_manifest(rows: list[dict]) -> pd.DataFrame:
    records, stats = [], []
    for row in rows:
        ep, pitch = row["episode_id"], row["dataset_pitch_number"]
        start, end = row["pitch_start_s"], row["pitch_end_s"]
        shots = pd.read_csv(SHOTS / f"{pitch}.csv")
        bounds = shots["shot_start"].to_numpy()
        for t in range(start, end):
            path = frame_path(ep, pitch, t)
            if not path.exists():
                continue
            # The saved frame is the first one at or after t (measured ~t + 0.02 s), so look
            # up the shot at that time rather than at t itself.
            idx = int((bounds <= t + FRAME_OFFSET_S).sum()) - 1
            records.append({
                "frame_id": path.stem,
                "episode_id": ep,
                "dataset_pitch_number": int(pitch),
                "t_episode": t,
                "t_pitch": t - start,
                "window": window_of(t, row),
                "shot_id": f"{pitch}_{max(idx, 0):03d}",
                "path": str(path.relative_to(ROOT)),
            })
        lengths = shots["shot_end"] - shots["shot_start"]
        stats.append({
            "episode_id": ep, "dataset_pitch_number": int(pitch), "company": row["company"],
            "duration_s": end - start, "n_frames": sum(
                1 for t in range(start, end) if frame_path(ep, pitch, t).exists()),
            "n_shots": len(shots), "median_shot_s": round(float(lengths.median()), 2),
            "mean_shot_s": round(float(lengths.mean()), 2),
            "max_shot_s": round(float(lengths.max()), 2),
        })
    df = pd.DataFrame(records)
    df["window"] = pd.Categorical(df["window"], categories=WINDOWS)
    df.to_parquet(FRAMES / "frames.parquet", index=False)
    pd.DataFrame(stats).to_csv(QC / "shot_stats.csv", index=False)
    return pd.DataFrame(stats)


def boundary_sheet(rows: list[dict], thumb_w: int = 192) -> Path:
    """One row per pitch: first and last frame of each window (6 thumbnails)."""
    thumb_h = thumb_w * 9 // 16
    label_w, label_h, pad = 170, 14, 4
    cell_h = thumb_h + label_h + pad
    sheet = Image.new("RGB", (label_w + 6 * (thumb_w + pad), len(rows) * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        y = i * cell_h
        ep, pitch = row["episode_id"], row["dataset_pitch_number"]
        draw.text((4, y + 4), f"{ep} #{pitch}", fill="black")
        draw.text((4, y + 20), row["company"][:24], fill="black")
        edges = [
            (row["pitch_start_s"], row["presentation_end_s"]),
            (row["presentation_end_s"], row["first_decision_s"]),
            (row["first_decision_s"], row["pitch_end_s"]),
        ]
        for w, (a, b) in enumerate(edges):
            for j, (t, tag) in enumerate([(a, "first"), (b - 1, "last")]):
                x = label_w + (2 * w + j) * (thumb_w + pad)
                p = frame_path(ep, pitch, t)
                if p.exists():
                    with Image.open(p) as im:
                        sheet.paste(im.resize((thumb_w, thumb_h)), (x, y + label_h))
                draw.text((x, y), f"{WINDOWS[w]} {tag} {t // 60:02d}:{t % 60:02d}", fill="black")
    out = QC / "window_boundaries.jpg"
    sheet.save(out, quality=85)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pitch", nargs="*", help="only these dataset_pitch_numbers")
    ap.add_argument("--force", action="store_true", help="redo frames and shots")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found on PATH")
    rows = load_pitches()
    todo = [r for r in rows if not args.pitch or r["dataset_pitch_number"] in args.pitch]
    FRAMES.mkdir(parents=True, exist_ok=True)
    SHOTS.mkdir(parents=True, exist_ok=True)
    QC.mkdir(parents=True, exist_ok=True)

    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_pitch, r, args.force): r for r in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                print(f"[{n}/{len(todo)}] {fut.result()}", flush=True)
            except Exception as e:  # keep going; report at the end
                failed.append(r["dataset_pitch_number"])
                print(f"[{n}/{len(todo)}] FAILED {r['episode_id']} "
                      f"{r['dataset_pitch_number']}: {e}", flush=True)
    if failed:
        sys.exit(f"Failed pitches: {' '.join(failed)} — rerun with --pitch {' '.join(failed)}")

    done = [r for r in rows if (SHOTS / f"{r['dataset_pitch_number']}.csv").exists()]
    stats = build_manifest(done)
    sheet = boundary_sheet(done)

    bad = stats[(stats.n_frames - stats.duration_s).abs() > 1]
    print(f"\nManifest: {stats.n_frames.sum()} frames, {stats.n_shots.sum()} shots, "
          f"{len(done)}/{len(rows)} pitches -> {FRAMES / 'frames.parquet'}")
    print(f"Shots per pitch: median {stats.n_shots.median():.0f}; "
          f"median shot length (median over pitches) {stats.median_shot_s.median():.2f} s")
    out = stats[(stats.median_shot_s < 1) | (stats.median_shot_s > 8)]
    if len(out):
        print("Shot-length outliers (median <1 s or >8 s):")
        print(out[["episode_id", "dataset_pitch_number", "company", "n_shots",
                   "median_shot_s"]].to_string(index=False))
    if len(bad):
        print("Frame-count mismatches:")
        print(bad[["episode_id", "dataset_pitch_number", "duration_s", "n_frames"]]
              .to_string(index=False))
    print(f"Boundary sheet: {sheet}\nShot stats: {QC / 'shot_stats.csv'}")


if __name__ == "__main__":
    main()
