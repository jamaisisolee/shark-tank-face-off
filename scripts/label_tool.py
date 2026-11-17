"""Step 6: keyboard labelling tool for expression labels (one crop at a time).

Shows only the face crop (no founder, pitch, window or outcome). Keys:
  tags first (toggle):  t = talking   f = face turned   o = occluded
  then the label (saves + next):
      1 = neutral   2 = happy   3 = surprised   4 = angry   5 = sad   6 = fear
      0 = uncertain (can't judge from this image)
  b = back (re-label the previous crop; the newest row wins)    q / Esc = save + quit

Pause any time: q / Esc, or close the window. Every label is written the moment you press the
key, so nothing is lost; re-run the same command to continue where you stopped.

Each annotator has their own file, annotations/labels/<annotator>.csv (rows are only appended,
never rewritten; the newest row for a face wins). Separate files mean two people can label on
two laptops and simply send/commit their file. Compare with scripts/compare_labels.py.

Needs only opencv, numpy and pandas. Lightweight run (no full project install, e.g. on a
teammate's laptop): uv run --no-project --with opencv-python --with pandas scripts/label_tool.py ...

Usage: uv run scripts/label_tool.py --annotator jan [--sample annotations/label_round1.csv]
       [--round 1] [--only-order 1-200]   (subset, e.g. for double-labelling)
Calibration (practice, kept separate): --round cal --only-order 1-50
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LABELS_DIR = ROOT / "annotations" / "labels"
FIELDS = ["face_id", "annotator", "round", "label", "talking", "turned", "occluded"]
LABELS = {ord("1"): "neutral", ord("2"): "happy", ord("3"): "surprised", ord("4"): "angry",
          ord("5"): "sad", ord("6"): "fear", ord("0"): "uncertain"}
TAGS = {ord("t"): "talking", ord("f"): "turned", ord("o"): "occluded"}
SHOW = 480
WIN = "expression labelling"


def read_img(path: Path) -> np.ndarray | None:
    """cv2.imread fails on Windows paths with non-ASCII characters (e.g. "Università"); read the
    bytes with numpy and decode instead, which works everywhere."""
    try:
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    except (FileNotFoundError, OSError):
        return None


def out_file(annotator: str) -> Path:
    return LABELS_DIR / f"{annotator}.csv"


def done_ids(annotator: str, rnd: str) -> set[str]:
    """Faces this annotator already labelled in this round (calibration = its own round)."""
    f = out_file(annotator)
    if not f.exists():
        return set()
    d = pd.read_csv(f, dtype=str)
    return set(d.loc[d["round"] == rnd, "face_id"])


def append(row: dict) -> None:
    out = out_file(row["annotator"])
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    # Follow the existing file's header, so files with older/extra columns stay aligned.
    fields = FIELDS if new else next(csv.reader(open(out)))
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        w.writerow(row)


def screen(img: np.ndarray, pos: int, total: int, tags: set[str], last: str) -> np.ndarray:
    face = cv2.resize(img, (SHOW, SHOW), interpolation=cv2.INTER_CUBIC)
    bar = np.full((150, SHOW, 3), 245, np.uint8)
    put = lambda txt, y, col=(30, 30, 30), s=0.5: cv2.putText(
        bar, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, 1, cv2.LINE_AA)
    put(f"{pos} / {total}", 22, s=0.6)
    on = lambda k: (0, 140, 0) if k in tags else (150, 150, 150)
    for i, (key, name) in enumerate([("t", "talking"), ("f", "turned"), ("o", "occluded")]):
        cv2.putText(bar, f"[{key}] {name}", (150 + i * 110, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    on(name), 2 if name in tags else 1, cv2.LINE_AA)
    put("1 neutral   2 happy   3 surprised   4 angry", 58)
    put("5 sad   6 fear   0 uncertain", 82)
    put("b back   q pause/quit (saved)", 106, (110, 110, 110))
    if last:
        put(f"saved: {last}", 136, (0, 100, 0))
    return np.vstack([face, bar])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--sample", default="annotations/label_round1.csv")
    ap.add_argument("--round", default="1", help="Use 'auto' for a combined sample with a source_round column")
    ap.add_argument("--only-order", default="", help="e.g. 1-200")
    a = ap.parse_args()
    annot = a.annotator.strip().lower()
    if not annot.isalnum():
        raise SystemExit("--annotator: use a plain name, letters/digits only (e.g. jan, cecilia)")

    s = pd.read_csv(ROOT / a.sample).sort_values("order")
    if a.round == "auto" and "source_round" not in s.columns:
        raise SystemExit("--round auto requires a source_round column in the sample")
    if a.only_order:
        lo, hi = map(int, a.only_order.split("-"))
        s = s[s.order.between(lo, hi)]
    items = list(s.itertuples())
    f = out_file(annot)
    if f.exists():
        old = set(pd.read_csv(f, dtype=str).label) - set(LABELS.values())
        if old:
            raise SystemExit(f"{f} contains labels from an older label set ({', '.join(sorted(old))}).\n"
                             f"Rename or move that file (e.g. to {f.stem}_old.csv) and start again.")
    done = set()
    if f.exists():
        prior = pd.read_csv(f, dtype=str)
        done = set(zip(prior["round"], prior["face_id"]))
    item_round = lambda r: str(r.source_round) if a.round == "auto" else a.round
    completed = lambda r: (item_round(r), r.face_id) in done
    i = next((k for k, r in enumerate(items) if not completed(r)), len(items))
    if i == len(items):
        print(f"All {len(items)} crops already labelled by {annot}.")
        return
    print(f"{annot}: {sum(map(completed, items))}/{len(items)} done, starting at #{i + 1}")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    tags, last, n_session, t_session = set(), "", 0, time.time()
    while i < len(items):
        r = items[i]
        img = read_img(ROOT / r.path)
        if img is None:
            raise SystemExit(f"Missing crop: {ROOT / r.path}\n(unzip the label pack inside the repo "
                             f"folder so that a 'data' folder sits next to 'scripts')")
        while True:
            cv2.imshow(WIN, screen(img, i + 1, len(items), tags, last))
            k = cv2.waitKey(100) & 0xFF
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:  # window closed = pause
                k = 27
            if k == 255:  # no key yet
                continue
            if k in TAGS:
                tags ^= {TAGS[k]}
            elif k in LABELS:
                append({"face_id": r.face_id, "annotator": annot, "round": item_round(r),
                        "label": LABELS[k], **{t: int(t in tags) for t in TAGS.values()}})
                last = f"#{i + 1} {LABELS[k]}" + (f" ({', '.join(sorted(tags))})" if tags else "")
                tags, i, n_session = set(), i + 1, n_session + 1
                break
            elif k == ord("b") and i > 0:
                tags, i, last = set(), i - 1, "back: re-label this one"
                break
            elif k in (ord("q"), 27):
                i = len(items) + 1
                break
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    mins = (time.time() - t_session) / 60
    saved = pd.read_csv(f, dtype=str)
    saved_pairs = set(zip(saved["round"], saved["face_id"]))
    left = sum((item_round(r), r.face_id) not in saved_pairs for r in items)
    print(f"Session: {n_session} crops in {mins:.1f} min "
          f"({60 * mins / max(n_session, 1):.1f} s per crop). Labels: {out_file(annot)}")
    print("All done for this set." if left == 0 else f"Paused: {left} left. Re-run the same command to continue.")


if __name__ == "__main__":
    main()
