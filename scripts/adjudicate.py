"""Step 6, Gate B: settle the label disagreements between two annotators, together.

Shows each crop where the two annotators gave different labels, with both answers. You agree
on the final answer and press its key (same keys as label_tool.py). Tags start as the union of
both annotators' tags; toggle them with t / f / o before pressing the label.
  1 neutral  2 happy  3 surprised  4 angry  5 sad  6 fear  0 uncertain (still unclear)
  b = back    q / Esc = pause (everything is saved; re-run the same command to continue)

Decisions go to annotations/labels/adjudicated_<round>.csv (append-only, newest row wins).
When every disagreement is settled, --export-all writes final labels from all rounds
to annotations/expression_labels.csv. For a single round, automatic export occurs only
if the existing file has no other rounds. Tags: if both agreed on the label, a tag is
set when either annotator set it.

Usage: uv run scripts/adjudicate.py --round 1 --annotators jan cecilia [--export]
"""

import argparse
import csv

import cv2
import numpy as np
import pandas as pd

from compare_labels import TAGS, load
from label_tool import LABELS, LABELS_DIR, ROOT, read_img
from label_tool import TAGS as TAG_KEYS

SHOW = 480
WIN = "adjudication"
FIELDS = ["face_id", "round", "label", *TAGS, "annotator_labels"]


def both(n1: str, n2: str, rnd: str, sample: str) -> pd.DataFrame:
    s = pd.read_csv(ROOT / sample)[["order", "face_id", "path"]]
    return s.join(load(n1, rnd).add_suffix(f"_{n1}"), on="face_id", how="inner") \
            .join(load(n2, rnd).add_suffix(f"_{n2}"), on="face_id", how="inner").sort_values("order")


def decided(f) -> pd.DataFrame:
    if not f.exists():
        return pd.DataFrame(columns=FIELDS).set_index("face_id")
    return pd.read_csv(f).drop_duplicates("face_id", keep="last").set_index("face_id")


def screen(img, r, n1, n2, pos, total, tags, last):
    face = cv2.resize(img, (SHOW, SHOW), interpolation=cv2.INTER_CUBIC)
    bar = np.full((190, SHOW, 3), 245, np.uint8)
    put = lambda txt, y, col=(30, 30, 30), s=0.5, w=1: cv2.putText(
        bar, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, s, col, w, cv2.LINE_AA)
    put(f"{pos} / {total}   crop #{r.order}", 22, s=0.6)
    for j, n in enumerate((n1, n2)):
        tg = ", ".join(t for t in TAGS if getattr(r, f"{t}_{n}") == 1)
        put(f"{n}: {getattr(r, f'label_{n}')}" + (f"  [{tg}]" if tg else ""), 50 + 24 * j,
            (150, 40, 0), 0.6, 2)
    for i, (key, name) in enumerate([("t", "talking"), ("f", "turned"), ("o", "occluded")]):
        on = name in tags
        cv2.putText(bar, f"[{key}] {name}", (10 + i * 120, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 140, 0) if on else (150, 150, 150), 2 if on else 1, cv2.LINE_AA)
    put("1 neutral  2 happy  3 surprised  4 angry  5 sad  6 fear  0 uncertain", 138)
    put("b back   q pause/quit (saved)", 160, (110, 110, 110))
    if last:
        put(last, 182, (0, 100, 0))
    return np.vstack([face, bar])


def final_rows(d: pd.DataFrame, n1: str, n2: str, adj: pd.DataFrame, rnd: str) -> pd.DataFrame:
    rows = []
    for r in d.itertuples():
        l1, l2 = getattr(r, f"label_{n1}"), getattr(r, f"label_{n2}")
        if l1 == l2:
            rows.append({"order": r.order, "face_id": r.face_id, "label": l1, "source": "agreed",
                         **{t: int(getattr(r, f"{t}_{n1}") or getattr(r, f"{t}_{n2}")) for t in TAGS}})
        elif r.face_id in adj.index:
            a = adj.loc[r.face_id]
            rows.append({"order": r.order, "face_id": r.face_id, "label": a.label,
                         "source": "adjudicated", **{t: int(a[t]) for t in TAGS}})
    out = pd.DataFrame(rows)
    out.insert(2, "round", rnd)
    out[[f"label_{n1}", f"label_{n2}"]] = d.set_index("face_id").loc[out.face_id, [f"label_{n1}", f"label_{n2}"]].to_numpy()
    return out


def export(d: pd.DataFrame, n1: str, n2: str, adj: pd.DataFrame, rnd: str) -> None:
    out = final_rows(d, n1, n2, adj, rnd)
    f = ROOT / "annotations" / "expression_labels.csv"
    if f.exists() and set(pd.read_csv(f, dtype={"round": str})["round"]) - {rnd}:
        raise SystemExit(f"{f} contains another round; use --export-all to preserve it")
    out.to_csv(f, index=False, lineterminator="\n")
    missing = len(d) - len(out)
    print(f"Wrote {len(out)} final labels -> {f}"
          + (f"  ({missing} disagreements not settled yet, left out)" if missing else ""))
    print(out.label.value_counts().to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="1")
    ap.add_argument("--annotators", nargs=2, required=True)
    ap.add_argument("--sample", default="annotations/label_round1.csv")
    ap.add_argument("--export", action="store_true", help="only write the final label file")
    ap.add_argument("--export-all", action="store_true", help="combine complete rounds 1-7 without overwriting earlier labels")
    ap.add_argument("--round1-annotator", help="Round 1 second annotator if different from later rounds")
    ap.add_argument("--decisions-only", action="store_true", help="save review decisions without exporting final labels")
    a = ap.parse_args()
    if a.decisions_only and (a.export or a.export_all):
        ap.error("--decisions-only cannot be combined with --export or --export-all")
    n1, n2 = [x.lower() for x in a.annotators]
    if a.export_all:
        parts = []
        for rnd, sample in (("1", "annotations/label_round1.csv"),
                            ("2", "annotations/label_round2.csv"),
                            ("3", "annotations/label_rare1.csv"),
                            ("4", "annotations/label_rare2.csv"),
                            ("5", "annotations/label_fear1.csv"),
                            ("6", "annotations/label_sad1.csv"),
                            ("7", "annotations/label_fear_only.csv")):
            second = a.round1_annotator.lower() if rnd == "1" and a.round1_annotator else n2
            expected = len(pd.read_csv(ROOT / sample))
            pair = both(n1, second, rnd, sample)
            if len(pair) != expected:
                raise SystemExit(f"Round {rnd}: only {len(pair)}/{expected} crops labelled by both annotators")
            rows = final_rows(pair, n1, second, decided(LABELS_DIR / f"adjudicated_{rnd}.csv"), rnd)
            if len(rows) != expected:
                raise SystemExit(f"Round {rnd}: {expected - len(rows)} disagreements remain unsettled")
            parts.append(rows)
        out = pd.concat(parts, ignore_index=True)
        f = ROOT / "annotations" / "expression_labels.csv"
        out.to_csv(f, index=False, lineterminator="\n")
        print(f"Wrote {len(out)} six-class labels from all rounds -> {f}")
        return
    d = both(n1, n2, a.round, a.sample)
    f = LABELS_DIR / f"adjudicated_{a.round}.csv"
    dis = list(d[d[f"label_{n1}"] != d[f"label_{n2}"]].itertuples())

    if not a.export:
        done = set(decided(f).index)
        pending = [r for r in dis if r.face_id not in done]
        i = 0
        print(f"{len(dis)} disagreements, {len(dis) - len(pending)} settled, {len(pending)} remaining")
        if pending:
            cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        last = ""
        while i < len(pending):
            r = pending[i]
            img = read_img(ROOT / r.path)
            if img is None:
                raise SystemExit(f"Missing crop: {ROOT / r.path}")
            tags = {t for t in TAGS if getattr(r, f"{t}_{n1}") == 1 or getattr(r, f"{t}_{n2}") == 1}
            while True:
                cv2.imshow(WIN, screen(img, r, n1, n2, i + 1, len(pending), tags, last))
                k = cv2.waitKey(100) & 0xFF
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    k = 27
                if k == 255:
                    continue
                if k in TAG_KEYS:
                    tags ^= {TAG_KEYS[k]}
                elif k in LABELS:
                    new = not f.exists()
                    fields = FIELDS if new else next(csv.reader(open(f)))  # follow the file's header
                    with open(f, "a", newline="") as fh:
                        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n", extrasaction="ignore", restval="")
                        if new:
                            w.writeheader()
                        w.writerow({"face_id": r.face_id, "round": a.round, "label": LABELS[k],
                                    **{t: int(t in tags) for t in TAGS},
                                    "annotator_labels": f"{getattr(r, f'label_{n1}')}|{getattr(r, f'label_{n2}')}"})
                    last, i = f"saved #{r.order}: {LABELS[k]}", i + 1
                    break
                elif k == ord("b") and i > 0:
                    i, last = i - 1, "back: decide this one again"
                    break
                elif k in (ord("q"), 27):
                    i = len(pending) + 1
                    break
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        left = len({r.face_id for r in dis} - set(decided(f).index))
        if left:
            print(f"Paused: {left} disagreements left. Re-run the same command to continue.")
            return
    if a.decisions_only:
        print(f"Round {a.round} decisions saved. Send {f} to the project owner.")
        return
    final_file = ROOT / "annotations" / "expression_labels.csv"
    if not a.export and final_file.exists():
        existing_rounds = set(pd.read_csv(final_file, dtype={"round": str})["round"])
        if existing_rounds - {a.round}:
            print(f"Round {a.round} decisions saved. Use --export-all after every round is complete.")
            return
    export(d, n1, n2, decided(f), a.round)


if __name__ == "__main__":
    main()
