"""Phase 4, step 1 (B2.15): can Tip-Adapter's memory be made to vote? VALIDATION only.

Pre-registered in EXECUTION_PLAN.md (Step 7, "Phase 4", section 4.2). For every feature version and
K, two vote options are tuned on the validation founders, exactly like the GATE:
    exp       GATE weighting exp(-beta(1 - cos)), GATE alpha x beta grid  (reproduces the GATE)
    zsoftmax  standardised top-m temperature softmax (memory_votes.py), alpha x tau x m grid
Selection: per feature version x K x vote option, the grid point with the best MEAN validation
macro-F1 over the 10 support draws (K = all: one draw); ties go to the earlier grid point.
Next to macro-F1 we report how often the memory CHANGES the zero-shot prediction: this is the
evidence of whether the memory is "on".

Fixed as at the GATE: ViT-B/16 face features, frozen zero-shot prompts, support pool, K values,
draws (seeds 0-9, <= 2 faces per founder per class), class-balanced cache values.
The zero-shot part always uses the raw features; the feature version only changes the memory
(stored faces and the query's copy used to compare with them), as at the GATE.

    uv run python scripts/phase4_memory.py                       # none + founder (step 1)
    uv run python scripts/phase4_memory.py --variants subspace:16 # later variants (step 2)

Writes data/predictions/phase4/memory_grid_<variants>.csv (every grid point) and
results/tables/phase4/memory_validation_<variants>.{csv,md} (selected settings). Test is never touched.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import macro_f1  # noqa: E402
from clip_features import load_features  # noqa: E402
from clip_tip_adapter import ALPHAS, BETAS, K_VALUES, SEEDS, SUPPORT, cache_values, draw_support  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, text_features  # noqa: E402
from identity_norm import normalise_features  # noqa: E402
from memory_votes import exp_weights, memory_votes, zsoftmax_weights  # noqa: E402
from predictions import ROOT, to_md  # noqa: E402

BACKBONE, VIEW = "ViT-B-16", "face"
# Pre-registered zsoftmax grid (EXECUTION_PLAN.md 4.2). alpha is on the zero-shot logit scale:
# on support faces the top-1 minus top-2 gap has median 0.58, top-1 minus bottom 2.65.
# Extended ONCE downwards (Phase 4 deviation 2): the first run selected alpha = 0.25 / tau = 0.5,
# the low edges, for most settings. The pre-registered grids were alpha 0.25-8, tau 0.5-8.
Z_ALPHAS = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
Z_TAUS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
Z_MS = [1, 5, 20, None]  # None = all stored faces
GRID_OUT = ROOT / "data" / "predictions" / "phase4"
TABLE_OUT = ROOT / "results" / "tables" / "phase4"


def memory_features(variant: str, feats: np.ndarray, row_of: pd.Series) -> np.ndarray:
    """Feature version used by the memory. 'none' / 'founder' are the GATE modes; step 2 adds more."""
    if variant in ("none", "founder"):
        return normalise_features(feats, row_of, variant)
    raise ValueError(f"unknown feature version {variant!r} (step 2 adds subspace / pca / randdir)")


def evaluate_grid(y, zs, q, draws):
    """Yield one row per (vote option, grid point): mean/sd macro-F1 and share changed vs zero-shot.

    q     : query features (validation faces) in the memory's feature version, or one array per
            draw (when the feature version itself is random, e.g. random directions)
    draws : list of (stored-face features, class-balanced values)
    """
    zs_pred = zs.argmax(axis=1)
    qs = q if isinstance(q, list) else [q] * len(draws)

    def score(votes_per_draw, alpha):
        preds = [(zs + alpha * v).argmax(axis=1) for v in votes_per_draw]
        return {"macro_F1_mean": np.mean([macro_f1(y, p) for p in preds]),
                "macro_F1_sd": np.std([macro_f1(y, p) for p in preds]),
                "changed": np.mean([np.mean(p != zs_pred) for p in preds]),
                # of all faces: memory turned a wrong zero-shot answer right / a right one wrong
                "fixed": np.mean([np.mean((p == y) & (zs_pred != y)) for p in preds]),
                "broken": np.mean([np.mean((p != y) & (zs_pred == y)) for p in preds])}

    cos = [qq @ keys.T for qq, (keys, _) in zip(qs, draws)]
    for beta in BETAS:
        votes = [memory_votes(exp_weights(c, beta), vals) for c, (_, vals) in zip(cos, draws)]
        for alpha in ALPHAS:
            yield {"vote": "exp", "alpha": alpha, "beta": beta, "tau": np.nan, "m": "",
                   **score(votes, alpha)}
    for tau in Z_TAUS:
        for m in Z_MS:
            votes = [memory_votes(zsoftmax_weights(c, tau, m), vals) for c, (_, vals) in zip(cos, draws)]
            for alpha in Z_ALPHAS:
                yield {"vote": "zsoftmax", "alpha": alpha, "beta": np.nan, "tau": tau,
                       "m": "all" if m is None else str(m), **score(votes, alpha)}


def edge_note(r: pd.Series) -> str:
    """Flag a selected value on the edge of its grid (pre-registered: extend once if so)."""
    if r.vote == "exp":
        alphas, edges = ALPHAS, [("beta", r.beta, BETAS)]
    else:
        # With m = 1 a single stored face votes with weight 1, so tau has no effect (every tau
        # ties and the first grid value wins): not an edge.
        alphas, edges = Z_ALPHAS, ([] if r.m == "1" else [("tau", r.tau, Z_TAUS)])
    edges.append(("alpha", r.alpha, alphas))
    return ", ".join(f"{n}={v:g} at {'low' if v == g[0] else 'high'} edge"
                     for n, v, g in edges if v in (g[0], g[-1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variants", nargs="+", default=["none", "founder"])
    args = ap.parse_args()

    val, pool = pd.read_csv(VALIDATION), pd.read_csv(SUPPORT)
    y = val["label"].map(OUR_CLASSES.index).to_numpy()
    feats, row_of = load_features(BACKBONE, VIEW)
    zs = 100 * feats[row_of[val["face_id"]].to_numpy()] @ text_features(BACKBONE).T
    zs_f1 = macro_f1(y, zs.argmax(axis=1))
    print(f"zero-shot {BACKBONE} {VIEW}, validation ({len(val)} faces): macro-F1 {zs_f1:.3f}")

    rows = []
    for variant in args.variants:
        fm = memory_features(variant, feats, row_of)
        q = fm[row_of[val["face_id"]].to_numpy()]
        for k in K_VALUES:
            seeds = [0] if k == "all" else list(SEEDS)
            draws = []
            for seed in seeds:
                sup = draw_support(pool, k, seed)
                draws.append((fm[row_of[sup["face_id"]].to_numpy()], cache_values(sup["label"])))
            for r in evaluate_grid(y, zs, q, draws):
                rows.append({"variant": variant, "K": str(k), "n_draws": len(draws), **r})
        print(f"  {variant}: grid done", flush=True)

    grid = pd.DataFrame(rows)
    tag = "_".join(v.replace(":", "") for v in args.variants)
    GRID_OUT.mkdir(parents=True, exist_ok=True)
    grid.to_csv(GRID_OUT / f"memory_grid_{tag}.csv", index=False)

    # Selection: best mean macro-F1 per variant x K x vote option; first grid point wins ties.
    best = grid.loc[grid.groupby(["variant", "K", "vote"], sort=False)["macro_F1_mean"].idxmax()].copy()
    best["edge"] = best.apply(edge_note, axis=1)
    best["delta_vs_zeroshot"] = best["macro_F1_mean"] - zs_f1
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    best.to_csv(TABLE_OUT / f"memory_validation_{tag}.csv", index=False)

    show = best.assign(
        setting=best.apply(lambda r: f"α={r.alpha:g}, β={r.beta:g}" if r.vote == "exp"
                           else f"α={r.alpha:g}, τ={r.tau:g}, m={r.m}", axis=1),
        F1=best.apply(lambda r: f"{r.macro_F1_mean:.3f} ± {r.macro_F1_sd:.3f}", axis=1),
        delta=(100 * best["delta_vs_zeroshot"]).round(1),
        changed=(100 * best["changed"]).round(1),
        fixbreak=best.apply(lambda r: f"{100 * r.fixed:.1f} / {100 * r.broken:.1f}", axis=1),
    )[["variant", "K", "vote", "setting", "F1", "delta", "changed", "fixbreak", "edge"]]
    show.columns = ["features", "K", "vote", "selected", "macro-F1 (mean ± SD over draws)",
                    "Δ vs zero-shot (F1 pts)", "% predictions changed", "% fixed / % broken",
                    "grid edge"]
    md = (f"# Phase 4.2: memory vote options, validation\n\nZero-shot {BACKBONE} {VIEW}: macro-F1 "
          f"{zs_f1:.3f} ({len(val)} faces, 18 founders). Settings selected on validation, so these "
          f"numbers are optimistic; differences under ~0.02 are noise.\n\n" + to_md(show) + "\n")
    (TABLE_OUT / f"memory_validation_{tag}.md").write_text(md)
    print("\n" + to_md(show))
    print(f"\nwrote {GRID_OUT.relative_to(ROOT)}/memory_grid_{tag}.csv and "
          f"{TABLE_OUT.relative_to(ROOT)}/memory_validation_{tag}.{{csv,md}}")


if __name__ == "__main__":
    main()
