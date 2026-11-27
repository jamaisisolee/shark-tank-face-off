"""Phase 4, step 2 (B2.14): remove identity DIRECTIONS from CLIP features. VALIDATION only.

Pre-registered in EXECUTION_PLAN.md (Step 7, "Phase 4", sections 4.1 and 4.2).

Feature versions (identity_norm.py): none, founder (GATE method), and, for k in {4, 8, 16, 24, 32,
44} and re-centring off/on, subspace (ours: the between-founder directions), pca (control: top
variance directions) and randdir (control: random directions, 5 seeds averaged). All directions
are fitted on the unlabelled faces of the 45 support founders only.

Methods, each with the GATE's own selection rules:
  probe              L2 logistic regression on the (standardised) features, lambda on validation
  probe+zeroshot     average of probe and zero-shot log-probabilities, lambda and weight w
  tip_adapter        memory in the feature version, zero-shot part raw; vote options "exp" (GATE)
                     and "zsoftmax" (memory_votes.py), grids as in phase4_memory.py
  zeroshot_proj      secondary: same directions removed from the image AND text features

Stage A (K = all): every feature version x method. Selection: per method, the (k, re-centring) of
  "subspace" with the best validation macro-F1 (Tip-Adapter: jointly with its vote option). The
  controls use the SAME k and re-centring (matched).
Stage B (K = 1, 4, 8, 16, 32, all; 10 draws): for each method, none / founder / subspace / pca /
  randdir at that method's selected (k, re-centring); hyperparameters per K as at the GATE.

    uv run python scripts/phase4_identity_subspace.py

Writes results/tables/phase4/subspace_{ksweep,selected,Kcurve}_validation.{csv,md},
data/predictions/phase4/subspace_selected.json (settings for the single test run) and
figures/phase4_k_sweep.{pdf,png}. Test faces are never scored (only excluded from standardisation).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import macro_f1  # noqa: E402
from clip_features import load_features  # noqa: E402
from clip_tip_adapter import K_VALUES, SEEDS, SUPPORT, cache_values, draw_support  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, text_features  # noqa: E402
from identity_norm import (RANDDIR_SEEDS, SUBSPACE_KS, SUBSPACE_MODES, normalise_features,  # noqa: E402
                           project_features, remove_directions)
from linear_probe import LAMS, WS, fit_logreg, log_softmax  # noqa: E402
from phase4_memory import BACKBONE, GRID_OUT, TABLE_OUT, VIEW, evaluate_grid  # noqa: E402
from predictions import ROOT, to_md  # noqa: E402

MANIFEST = ROOT / "annotations" / "four_class" / "manifest.csv"
FIG = ROOT / "figures" / "phase4_k_sweep"
METHODS = ["probe", "probe+zeroshot", "tip_adapter", "zeroshot_proj"]


# ---------------------------------------------------------------- feature versions
def config_name(mode: str, k: int = 0, recentre: bool = False) -> str:
    return mode if mode in ("none", "founder") else f"{mode}:k={k}{':rc' if recentre else ''}"


def build(mode, k, recentre, feats, row_of):
    """List of (features, directions) for one feature version (randdir: one per seed)."""
    if mode in ("none", "founder"):
        return [(normalise_features(feats, row_of, mode), None)]
    seeds = RANDDIR_SEEDS if mode == "randdir" else [0]
    return [project_features(feats, row_of, mode, k, recentre, seed=s) for s in seeds]


# ---------------------------------------------------------------- methods
def probe_grid(versions, pool, k, y, zs_logp, val_rows, fit_rows, row_of):
    """{(lam, w): [macro-F1 per (version, draw)]}, probe + zero-shot combination as at the GATE."""
    f1 = {(lam, w): [] for lam in LAMS for w in WS}
    for F, _ in versions:
        mu, sd = F[fit_rows].mean(axis=0), F[fit_rows].std(axis=0) + 1e-6  # as linear_probe.py
        x = (F - mu) / sd
        xv = x[val_rows]
        for seed in ([0] if k == "all" else SEEDS):
            sup = draw_support(pool, k, seed)
            xs, ys = x[row_of[sup["face_id"]].to_numpy()], sup["label"].map(OUR_CLASSES.index).to_numpy()
            for lam in LAMS:
                wts, bias = fit_logreg(xs, ys, lam, balanced=(k == "all"))
                lp = log_softmax(xv @ wts + bias)
                for w in WS:
                    f1[(lam, w)].append(macro_f1(y, ((1 - w) * lp + w * zs_logp).argmax(axis=1)))
    return f1


def probe_best(f1: dict, alone: bool) -> dict:
    keys = [key for key in f1 if key[1] == 0] if alone else list(f1)
    lam, w = max(keys, key=lambda key: np.mean(f1[key]))  # first in grid order wins ties
    return {"macro_F1_mean": np.mean(f1[(lam, w)]), "macro_F1_sd": np.std(f1[(lam, w)]),
            "setting": f"λ={lam:g}" + ("" if alone else f", w={w:g}"), "lam": lam, "w": w}


def tip_grid(versions, pool, k, y, zs, val_rows, row_of) -> pd.DataFrame:
    qs, draws = [], []
    for F, _ in versions:
        for seed in ([0] if k == "all" else SEEDS):
            sup = draw_support(pool, k, seed)
            qs.append(F[val_rows])
            draws.append((F[row_of[sup["face_id"]].to_numpy()], cache_values(sup["label"])))
    return pd.DataFrame(list(evaluate_grid(y, zs, qs, draws)))


def tip_best(grid: pd.DataFrame, vote: str | None) -> dict:
    g = grid if vote is None else grid[grid["vote"] == vote]
    r = g.loc[g["macro_F1_mean"].idxmax()]
    setting = (f"{r.vote}: α={r.alpha:g}, β={r.beta:g}" if r.vote == "exp"
               else f"{r.vote}: α={r.alpha:g}, τ={r.tau:g}, m={r.m}")
    return {**r.to_dict(), "setting": setting}


def zeroshot_proj(versions, k, y, val_rows, text):
    """Secondary: zero-shot with the directions removed from image AND text (text not re-centred)."""
    f1 = [macro_f1(y, (F[val_rows] @ remove_directions(text.astype(np.float64), D, k).T).argmax(axis=1))
          for F, D in versions]
    return {"macro_F1_mean": np.mean(f1), "macro_F1_sd": np.std(f1), "setting": ""}


# ---------------------------------------------------------------- main
def main() -> None:
    m = pd.read_csv(MANIFEST)
    val, pool = pd.read_csv(VALIDATION), pd.read_csv(SUPPORT)
    y = val["label"].map(OUR_CLASSES.index).to_numpy()
    feats, row_of = load_features(BACKBONE, VIEW)
    text = text_features(BACKBONE)
    val_rows = row_of[val["face_id"]].to_numpy()
    held_out = set(m.loc[m["split"].isin(["validation", "test"]), "face_id"])
    fit_rows = row_of[~row_of.index.isin(held_out)].to_numpy()  # standardisation, as at the GATE
    zs = 100 * feats[val_rows] @ text.T
    zs_logp, zs_f1 = log_softmax(zs), macro_f1(y, zs.argmax(axis=1))
    print(f"zero-shot {BACKBONE} {VIEW}, validation: macro-F1 {zs_f1:.3f}")

    # ------------------------------------------------ Stage A: K = all, every feature version
    configs = [("none", 0, False), ("founder", 0, False)] + [
        (mode, k, rc) for mode in SUBSPACE_MODES for k in SUBSPACE_KS for rc in (False, True)]
    rows, cache = [], {}
    for mode, k, rc in configs:
        versions = build(mode, k, rc, feats, row_of)
        cache[(mode, k, rc)] = versions
        name = config_name(mode, k, rc)
        f1 = probe_grid(versions, pool, "all", y, zs_logp, val_rows, fit_rows, row_of)
        tg = tip_grid(versions, pool, "all", y, zs, val_rows, row_of)
        res = {"probe": probe_best(f1, alone=True), "probe+zeroshot": probe_best(f1, alone=False),
               "tip_adapter:exp": tip_best(tg, "exp"), "tip_adapter:zsoftmax": tip_best(tg, "zsoftmax")}
        if mode not in ("none", "founder"):
            res["zeroshot_proj"] = zeroshot_proj(versions, k, y, val_rows, text)
        for method, r in res.items():
            rows.append({"config": name, "mode": mode, "k": k, "recentre": rc, "method": method,
                         **{c: r.get(c, np.nan) for c in ["macro_F1_mean", "macro_F1_sd", "setting",
                                                          "changed", "fixed", "broken"]}})
        print(f"  stage A {name}: done", flush=True)
    sweep = pd.DataFrame(rows)
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(TABLE_OUT / "subspace_ksweep_validation.csv", index=False)

    # Selection (pre-registered): per method, best (k, recentre) of "subspace" at K = all.
    selected = {}
    ours = sweep[sweep["mode"] == "subspace"]
    for method in METHODS:
        cand = ours[ours["method"].str.startswith(method) if method == "tip_adapter"
                    else ours["method"] == method]
        r = cand.loc[cand["macro_F1_mean"].idxmax()]  # first config in order wins ties
        selected[method] = {"k": int(r.k), "recentre": bool(r.recentre),
                            "vote": r.method.split(":")[1] if method == "tip_adapter" else None,
                            "validation_macro_F1": round(float(r.macro_F1_mean), 4)}
    print("\nselected (k, re-centring):", json.dumps(selected, indent=1))

    # ------------------------------------------------ Stage B: K curves at the selected settings
    krows = []
    for method in ["probe", "probe+zeroshot", "tip_adapter"]:
        s = selected[method]
        variants = [("none", 0, False), ("founder", 0, False)] + [
            (mode, s["k"], s["recentre"]) for mode in SUBSPACE_MODES]
        for mode, k_dirs, rc in variants:
            versions = cache[(mode, k_dirs, rc)]
            for K in K_VALUES:
                if method == "tip_adapter":
                    tg = tip_grid(versions, pool, K, y, zs, val_rows, row_of)
                    results = {v: tip_best(tg, v) for v in ["exp", "zsoftmax"]}
                else:
                    f1 = probe_grid(versions, pool, K, y, zs_logp, val_rows, fit_rows, row_of)
                    results = {None: probe_best(f1, alone=(method == "probe"))}
                for vote, r in results.items():
                    krows.append({"method": method, "vote": vote or "", "selected_vote": vote == s["vote"],
                                  "features": mode, "config": config_name(mode, k_dirs, rc), "K": str(K),
                                  **{c: r.get(c, np.nan) for c in ["macro_F1_mean", "macro_F1_sd",
                                                                   "setting", "changed", "fixed", "broken"]}})
            print(f"  stage B {method} {config_name(mode, k_dirs, rc)}: done", flush=True)
    kcurve = pd.DataFrame(krows)
    kcurve.to_csv(TABLE_OUT / "subspace_Kcurve_validation.csv", index=False)

    GRID_OUT.mkdir(parents=True, exist_ok=True)
    (GRID_OUT / "subspace_selected.json").write_text(json.dumps(
        {"backbone": BACKBONE, "view": VIEW, "zeroshot_validation_macro_F1": round(zs_f1, 4),
         "selected": selected}, indent=2) + "\n")
    pd.DataFrame([{"method": k, **v} for k, v in selected.items()]).to_csv(
        TABLE_OUT / "subspace_selected_validation.csv", index=False)
    write_markdown(sweep, kcurve, selected, zs_f1)
    plot_sweep(sweep, selected, zs_f1)


# ---------------------------------------------------------------- reporting
def write_markdown(sweep, kcurve, selected, zs_f1):
    fmt = lambda r: f"{r.macro_F1_mean:.3f}"  # noqa: E731
    lines = [f"# Phase 4.1: identity-direction removal, validation (post-GATE)\n",
             f"Zero-shot {BACKBONE} {VIEW}: macro-F1 {zs_f1:.3f}. All settings chosen on these 500 faces, "
             "so the numbers are optimistic; differences under ~0.02 are noise. Controls use the same k "
             "and re-centring as ours (matched). randdir = mean over 5 random seeds.\n",
             "## Selected settings (stage A, K = all)\n",
             to_md(pd.DataFrame([{"method": k, "k": v["k"], "re-centring": v["recentre"],
                                  "vote": v["vote"] or "", "validation macro-F1": v["validation_macro_F1"]}
                                 for k, v in selected.items()])) + "\n"]
    for method in ["probe", "probe+zeroshot", "tip_adapter:zsoftmax", "tip_adapter:exp", "zeroshot_proj"]:
        x = sweep[sweep["method"] == method]
        ref = {r.config: fmt(r) for r in x[x["mode"].isin(["none", "founder"])].itertuples()}
        t = x[x["mode"].isin(SUBSPACE_MODES)].assign(F1=lambda d: d.apply(fmt, axis=1))
        piv = t.pivot_table(index=["k", "recentre"], columns="mode", values="F1", aggfunc="first")
        piv = piv[[c for c in SUBSPACE_MODES if c in piv]].reset_index()
        lines += [f"## k sweep, {method}, K = all\n",
                  (f"none {ref.get('none', '–')}, founder {ref.get('founder', '–')}\n" if ref else
                   f"(reference: zero-shot without projection {zs_f1:.3f})\n"),
                  to_md(piv) + "\n"]
    k = kcurve.assign(F1=lambda d: d.apply(lambda r: f"{r.macro_F1_mean:.3f} ± {r.macro_F1_sd:.3f}", axis=1))
    k = k[(k["method"] != "tip_adapter") | k["selected_vote"]]
    piv = k.pivot_table(index=["method", "features"], columns="K", values="F1", aggfunc="first")
    piv = piv[[c for c in [str(x) for x in K_VALUES] if c in piv]].reset_index()
    lines += ["## K curves at the selected settings (mean ± SD over draws; Tip-Adapter: selected vote)\n",
              to_md(piv) + "\n"]
    tip = kcurve[(kcurve["method"] == "tip_adapter") & kcurve["selected_vote"]]
    tip = tip.assign(chg=lambda d: d.apply(lambda r: f"{100 * r.changed:.1f} ({100 * r.fixed:.1f}/"
                                                     f"{100 * r.broken:.1f})", axis=1))
    piv = tip.pivot_table(index="features", columns="K", values="chg", aggfunc="first")
    piv = piv[[c for c in [str(x) for x in K_VALUES] if c in piv]].reset_index()
    lines += ["## Tip-Adapter: % predictions changed vs zero-shot (% fixed / % broken)\n", to_md(piv) + "\n"]
    (TABLE_OUT / "subspace_validation.md").write_text("\n".join(lines))
    print(f"\nwrote {TABLE_OUT.relative_to(ROOT)}/subspace_*")


def plot_sweep(sweep, selected, zs_f1):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    panels = [("probe", "Linear probe"), ("probe+zeroshot", "Probe + zero-shot"),
              ("tip_adapter:" + (selected["tip_adapter"]["vote"] or "zsoftmax"), "Tip-Adapter"),
              ("zeroshot_proj", "Zero-shot (image + text projected)")]
    style = {"subspace": ("#2a78d6", "o", "identity directions (ours)"),
             "pca": ("#eb6834", "s", "top-variance directions (PCA)"),
             "randdir": ("#1baf7a", "^", "random directions")}
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.3), sharey=True)
    for ax, (method, title) in zip(axes, panels):
        base = method.split(":")[0]
        rc = selected[base]["recentre"]
        x = sweep[(sweep["method"] == method)]
        for mode, (col, mk, lab) in style.items():
            d = x[(x["mode"] == mode) & (x["recentre"] == rc)].sort_values("k")
            ax.plot(d["k"], d["macro_F1_mean"], color=col, marker=mk, ms=3, lw=1.2, label=lab)
        for cfg, ls, lab in [("none", ":", "raw"), ("founder", "--", "founder mean (GATE)")]:
            r = x[x["config"] == cfg]
            if len(r):
                ax.axhline(r["macro_F1_mean"].iloc[0], color="#52514e", ls=ls, lw=0.9, label=lab)
        ax.axhline(zs_f1, color="#8a8985", lw=0.6, label="zero-shot")
        ax.set_title(f"{title}\n(re-centring {'on' if rc else 'off'})", fontsize=7.5, loc="left")
        ax.set_xticks(SUBSPACE_KS)
        ax.set_xlabel("k directions removed")
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    axes[0].set_ylabel("validation macro-F1 (K = all)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG.relative_to(ROOT)}.pdf/.png")


if __name__ == "__main__":
    main()
