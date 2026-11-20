"""Rescore every Phase 1-2 validation prediction with the shared scorer (evaluate.py).

GATE preparation (NEXT_STEPS Phase 2, Cecilia). Validation only: no test face is scored here.

1. Older prediction files (EmoNet, calibrated models) lack the shared-format columns
   (view, method, backbone, K, seed). Copies in the shared format are written to
   data/predictions/shared/; the original files are not changed.
2. evaluate.py is run on three groups of runs, each with its own output folder:
     data/results/eval/headline/validation/     main comparison, Δ vs zero-shot ViT-B/16 face
     data/results/eval/tip_adapter/validation/  Tip-Adapter K-curve, identity normalisation + controls
     data/results/eval/linear_probe/validation/ linear probe K-curve, alone and + zero-shot

If data/faces/faces.parquet (blur / face-size columns) is missing, those two columns are
skipped. They are only used by the error analysis, never by the scores.

    uv run python scripts/rescore_validation.py
"""

from pathlib import Path

import pandas as pd

import predictions as P

PRED = P.ROOT / "data" / "predictions"
SHARED = PRED / "shared"
OUT = P.ROOT / "data" / "results" / "eval"
CLASS_COLS = [f"p_{c}" for c in P.CLASSES]

# old file -> (method, backbone) in the shared format; all are face view, no support draws
TO_CONVERT = {
    "emonet_4class.csv": ("emonet", "EmoNet"),
    "emonet_face_calibrated.csv": ("emonet+calib", "EmoNet"),
    "clip_zeroshot_RN50_face_calibrated.csv": ("zeroshot+calib", "RN50"),
    "clip_zeroshot_ViT-B-16_face_calibrated.csv": ("zeroshot+calib", "ViT-B-16"),
    "zeroshot_RN50+emonet_face_calibrated.csv": ("zeroshot+emonet+calib", "RN50"),
    "zeroshot_ViT-B-16+emonet_face_calibrated.csv": ("zeroshot+emonet+calib", "ViT-B-16"),
}


def patch_missing_quality_columns() -> None:
    if P.FACES.exists():
        return
    print(f"note: {P.FACES.relative_to(P.ROOT)} not found; blur / face-size columns skipped (scores unaffected)")

    def load_faces(split: str) -> pd.DataFrame:
        if split not in P.SPLITS:
            raise SystemExit(f"unknown split {split!r}; choose from {list(P.SPLITS)}")
        m = pd.read_csv(P.MANIFEST)
        return m[P.SPLITS[split](m)].reset_index(drop=True)

    P.load_faces = load_faces


def convert() -> list[Path]:
    SHARED.mkdir(parents=True, exist_ok=True)
    out = []
    for name, (method, backbone) in TO_CONVERT.items():
        d = pd.read_csv(PRED / name)
        s = pd.DataFrame({"face_id": d["face_id"], "view": "face", "method": method,
                          "backbone": backbone, "K": None, "seed": None})
        s[CLASS_COLS] = d[CLASS_COLS].to_numpy()
        s["pred"] = d["pred"]
        path = SHARED / name
        s.to_csv(path, index=False)
        out.append(path)
    # the combined model chosen by founder-grouped CV on support (fusion.py): short method name
    f = pd.read_csv(PRED / "fusion_selected.csv")
    f["method"] = "combined(probe+zeroshot+emonet)"
    f["K"] = None  # fitted on all support faces, one fit: not a K-curve point
    path = SHARED / "combined_selected.csv"
    f.to_csv(path, index=False)
    out.append(path)
    return out


def main() -> None:
    patch_missing_quality_columns()
    import evaluate  # after the patch, so evaluate uses the same load_faces

    evaluate.load_faces = P.load_faces
    shared = convert()
    zs = [PRED / f"clip_zeroshot_{b}_{v}.csv" for b in ("RN50", "ViT-B-16") for v in ("face", "wide")]
    probe_face = [PRED / "phase2" / "preds_linear_probe_face_founder.csv"]  # best probe, for the headline

    groups = {
        "headline": (zs + shared + probe_face, "zeroshot ViT-B-16 face"),
        "tip_adapter": ([PRED / "phase2" / "preds_tip_adapter.csv"] + zs, "zeroshot ViT-B-16 face"),
        "linear_probe": (sorted((PRED / "phase2").glob("preds_linear_probe_*.csv")) + zs, "zeroshot ViT-B-16 face"),
    }
    for group, (files, ref) in groups.items():
        preds = P.load_predictions(files)
        # zero-shot files store K = 0 / seed = 0; the shared format leaves them empty ("-")
        zs_rows = preds["method"] == "zeroshot"
        preds.loc[zs_rows, ["K", "seed"]] = "-"
        if group == "headline":  # keep the probe at K = all only (its K-curve is in its own group)
            lp = preds["method"].str.startswith("linear_probe")
            preds = preds[~lp | (preds["K"] == "all")]
        md = evaluate.evaluate_split(preds, "validation", ref, evaluate.N_BOOT, OUT / group / "validation")
        print(f"== {group} ==\n{md}\n")


if __name__ == "__main__":
    main()
