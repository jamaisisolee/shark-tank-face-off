"""Write FAKE prediction files, for testing the analysis scripts before real models run.

Each fake model is right with a fixed probability, lower for turned, occluded or
blurry faces, so the error analysis has something to show. The numbers mean nothing.

    uv run python scripts/make_fake_predictions.py
    → data/predictions/fake/*.csv  (never mix these with real results)
"""

import numpy as np
import pandas as pd

from predictions import CLASSES, MANIFEST, ROOT, load_faces

OUT = ROOT / "data" / "predictions" / "fake"

# method, backbone, view, K, seeds, base probability of being right
FAKE_RUNS = [
    ("zeroshot", "ViT-B/16", "face", None, [None], 0.45),
    ("tip_adapter", "ViT-B/16", "face", 16, range(10), 0.60),
    ("tip_adapter_idnorm", "ViT-B/16", "face", 16, range(10), 0.65),
    ("linear_probe", "ViT-B/16", "face", 16, range(10), 0.55),
    ("emonet", None, "face", None, [None], 0.50),
]


def fake_run(faces, method, backbone, view, k, seed, p_right, rng):
    p = np.full(len(faces), p_right)
    p -= 0.15 * faces["turned"] + 0.15 * faces["occluded"] + 0.05 * faces["talking"]
    p -= 0.10 * (faces["sharpness"] == "blurry").to_numpy()
    right = rng.random(len(faces)) < p.clip(0.05, 0.95)
    wrong = rng.choice(CLASSES, len(faces))
    pred = np.where(right, faces["label"], wrong)

    # Probabilities consistent with the prediction.
    probs = rng.dirichlet(np.ones(len(CLASSES)), len(faces)) * 0.5
    probs[np.arange(len(faces)), [CLASSES.index(c) for c in pred]] += 0.5
    out = pd.DataFrame({"face_id": faces["face_id"], "view": view, "method": method,
                        "backbone": backbone, "K": k, "seed": seed})
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = probs[:, i]
    out["pred"] = pred
    return out


def main():
    rng = np.random.default_rng(0)
    faces = pd.concat([load_faces(s) for s in ["validation", "test_random", "test_targeted"]])
    OUT.mkdir(parents=True, exist_ok=True)
    for method, backbone, view, k, seeds, p_right in FAKE_RUNS:
        runs = [fake_run(faces, method, backbone, view, k, s, p_right, rng) for s in seeds]
        path = OUT / f"{method}.csv"
        pd.concat(runs).to_csv(path, index=False)
        print(f"wrote {path.relative_to(ROOT)} ({len(seeds)} seed(s), {len(faces)} faces each)")
    print(f"faces from {MANIFEST.relative_to(ROOT)}; THESE PREDICTIONS ARE FAKE")


if __name__ == "__main__":
    main()
