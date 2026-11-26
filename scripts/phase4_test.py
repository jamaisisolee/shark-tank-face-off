"""Phase 4, step 4: the single post-GATE test run (EXECUTION_PLAN.md, Step 7, "Phase 4").

Settings were frozen and pushed before this script was first run (commit f0b5025). The script:

  1. Re-derives every per-K hyperparameter on VALIDATION with the GATE rule (as in
     phase4_identity_subspace.py) and STOPS unless each validation macro-F1 equals the committed
     table results/tables/phase4/subspace_Kcurve_validation.csv. So the test run provably uses the
     frozen settings.
  2. Writes test predictions (both test sets) in the shared format:
       tip_adapter[zsoftmax]   memory with the new vote, at the selected (k, re-centring)
       linear_probe            probe alone
       linear_probe+zeroshot   probe + zero-shot
       zeroshot_proj           zero-shot with the directions removed from image and text (secondary)
     each for raw (none), founder (GATE), subspace (ours), pca and randdir (matched controls).
  3. Scores them with evaluate.py (founder bootstrap, 2,000 samples; paired Δ vs the raw run at the
     same K), checks the raw / founder probe runs reproduce the published GATE test tables, and
     applies the pre-registered claim rules (section 4.4).

    uv run python scripts/phase4_test.py --confirm

Writes data/predictions/phase4/test/*.csv, data/results/eval/phase4/... and
results/tables/phase4/test/ (metrics + summary.md with the claim verdicts).
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clip_features import load_features  # noqa: E402
from clip_tip_adapter import K_VALUES, SEEDS, SUPPORT, cache_values, draw_support  # noqa: E402
from clip_zeroshot import OUR_CLASSES, VALIDATION, text_features  # noqa: E402
from evaluate import evaluate_split  # noqa: E402
from identity_norm import remove_directions  # noqa: E402
from linear_probe import fit_logreg, log_softmax  # noqa: E402
from memory_votes import memory_votes, zsoftmax_weights  # noqa: E402
from phase4_identity_subspace import build, config_name, probe_best, probe_grid, tip_best, tip_grid  # noqa: E402
from phase4_memory import BACKBONE, GRID_OUT, TABLE_OUT, VIEW  # noqa: E402
from predictions import ROOT, load_faces, load_predictions, to_md  # noqa: E402

PRED_OUT = GRID_OUT / "test"
EVAL_OUT = ROOT / "data" / "results" / "eval" / "phase4"
RES_OUT = TABLE_OUT / "test"
PUBLISHED = ROOT / "results" / "tables" / "eval"
SPLITS = ["test_random", "test_targeted"]
GROUPS = {"probe": "linear_probe", "probe+zeroshot": "linear_probe+zeroshot", "tip_adapter": "tip_adapter[zsoftmax]"}
P_COLS = [f"p_{c}" for c in OUR_CLASSES]


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def tag(mode, k, rc):
    return mode if mode in ("none", "founder") else f"{mode}-k{k}{'rc' if rc else ''}"


def frame(face_ids, probs, method, norm, K, seed):
    d = pd.DataFrame({"face_id": face_ids, "view": VIEW, "method": method, "norm": norm,
                      "backbone": BACKBONE, "K": K, "seed": seed})
    d[P_COLS] = probs
    d["pred"] = [OUR_CLASSES[i] for i in probs.argmax(axis=1)]
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--confirm", action="store_true", help="required: this scores the test sets")
    args = ap.parse_args()
    if not args.confirm:
        raise SystemExit("this is the single post-GATE test run; rerun with --confirm")

    sel = json.loads((GRID_OUT / "subspace_selected.json").read_text())["selected"]
    frozen = pd.read_csv(TABLE_OUT / "subspace_Kcurve_validation.csv", dtype={"K": str})
    val, pool = pd.read_csv(VALIDATION), pd.read_csv(SUPPORT)
    test = pd.concat([load_faces(s) for s in SPLITS]).drop_duplicates("face_id")
    y = val["label"].map(OUR_CLASSES.index).to_numpy()
    feats, row_of = load_features(BACKBONE, VIEW)
    text = text_features(BACKBONE)
    vr, tr = row_of[val["face_id"]].to_numpy(), row_of[test["face_id"]].to_numpy()
    held_out = set(pd.concat([load_faces(s) for s in ["validation", *SPLITS]])["face_id"])
    fit_rows = row_of[~row_of.index.isin(held_out)].to_numpy()
    zs_val, zs_test = 100 * feats[vr] @ text.T, 100 * feats[tr] @ text.T
    zs_logp_val, zs_logp_test = log_softmax(zs_val), log_softmax(zs_test)
    PRED_OUT.mkdir(parents=True, exist_ok=True)
    zs_frame = frame(test["face_id"], softmax(zs_test), "zeroshot", "none", np.nan, np.nan)

    # ---------------------------------------------------------- 1 + 2: re-derive, check, predict
    files = []
    for group, method in GROUPS.items():
        s = sel[group]
        variants = [("none", 0, False), ("founder", 0, False)] + [(m, s["k"], s["recentre"])
                                                                  for m in ["subspace", "pca", "randdir"]]
        built = {v: build(*v, feats, row_of) for v in variants}
        for K in K_VALUES:
            frames = [zs_frame] if group == "tip_adapter" else []
            for mode, k_dirs, rc in variants:
                versions = built[(mode, k_dirs, rc)]
                if group == "tip_adapter":
                    best = tip_best(tip_grid(versions, pool, K, y, zs_val, vr, row_of), s["vote"])
                else:
                    best = probe_best(probe_grid(versions, pool, K, y, zs_logp_val, vr, fit_rows, row_of),
                                      alone=(group == "probe"))
                ref = frozen[(frozen["method"] == group) & (frozen["features"] == mode) & (frozen["K"] == str(K))
                             & ((frozen["vote"].fillna("") == (s["vote"] or "")) if group == "tip_adapter" else True)]
                assert len(ref) == 1 and np.isclose(ref["macro_F1_mean"].iloc[0], best["macro_F1_mean"], atol=1e-12), \
                    f"frozen validation selection not reproduced: {group} {mode} K={K}"
                for vi, (F, _) in enumerate(versions):
                    for draw in ([0] if K == "all" else SEEDS):
                        sup = draw_support(pool, K, draw)
                        seed = vi * 100 + draw  # randdir: direction seed x support draw
                        if group == "tip_adapter":
                            m = None if best["m"] == "all" else int(best["m"])
                            w = zsoftmax_weights(F[tr] @ F[row_of[sup["face_id"]].to_numpy()].T, best["tau"], m)
                            probs = softmax(zs_test + best["alpha"] * memory_votes(w, cache_values(sup["label"])))
                        else:
                            mu, sd = F[fit_rows].mean(axis=0), F[fit_rows].std(axis=0) + 1e-6
                            x = (F - mu) / sd
                            wts, bias = fit_logreg(x[row_of[sup["face_id"]].to_numpy()],
                                                   sup["label"].map(OUR_CLASSES.index).to_numpy(),
                                                   best["lam"], balanced=(K == "all"))
                            lp = log_softmax(x[tr] @ wts + bias)
                            probs = softmax((1 - best["w"]) * lp + best["w"] * zs_logp_test)
                        frames.append(frame(test["face_id"], probs, method, tag(mode, k_dirs, rc), str(K), seed))
            path = PRED_OUT / f"{group}_K{K}.csv"
            pd.concat(frames).to_csv(path, index=False)
            files.append((group, K, path, f"{method} {BACKBONE} {VIEW} K={K}"))
        print(f"{group}: validation selections reproduced; test predictions written", flush=True)

    # Secondary: zero-shot with the directions removed from image and text.
    s = sel["zeroshot_proj"]
    frames = [zs_frame]
    for mode in ["subspace", "pca", "randdir"]:
        for vi, (F, D) in enumerate(build(mode, s["k"], s["recentre"], feats, row_of)):
            logits = 100 * F[tr] @ remove_directions(text.astype(np.float64), D, s["k"]).T
            frames.append(frame(test["face_id"], softmax(logits), "zeroshot_proj",
                                tag(mode, s["k"], s["recentre"]), np.nan, vi))
    path = PRED_OUT / "zeroshot_proj.csv"
    pd.concat(frames).to_csv(path, index=False)
    files.append(("zeroshot_proj", "-", path, f"zeroshot {BACKBONE} {VIEW}"))

    # ---------------------------------------------------------- 3: score with evaluate.py
    metrics = []
    for group, K, path, ref in files:
        preds = load_predictions([path])
        for split in SPLITS:
            out = EVAL_OUT / f"{group}_K{K}" / split
            out.mkdir(parents=True, exist_ok=True)
            evaluate_split(preds, split, ref, 2000, out)
            metrics.append(pd.read_csv(out / "metrics.csv", dtype={"K": str}).assign(group=group, split=split))
    m = pd.concat(metrics, ignore_index=True)
    m = m[~((m["method"] == "zeroshot") & (m["group"] != "zeroshot_proj"))]  # keep one zero-shot row per split
    RES_OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(RES_OUT / "metrics.csv", index=False)
    changed = memory_changed(files, zs_frame)
    integrity = check_published(m)
    summary(m, changed, integrity, sel)


def memory_changed(files, zs_frame) -> pd.DataFrame:
    """Share of test predictions the memory changes vs zero-shot (mean over seeds), per split."""
    zs = zs_frame.set_index("face_id")["pred"]
    rows = []
    for group, K, path, _ in files:
        if group != "tip_adapter":
            continue
        d = pd.read_csv(path)
        d = d[d["method"] != "zeroshot"]
        for split in SPLITS:
            ids = set(load_faces(split)["face_id"])
            x = d[d["face_id"].isin(ids)]
            share = (x["pred"].to_numpy() != zs.loc[x["face_id"]].to_numpy())
            x = x.assign(changed=share)
            for norm, g in x.groupby("norm"):
                rows.append({"split": split, "K": str(K), "norm": norm, "changed": g.groupby("seed")["changed"].mean().mean()})
    return pd.DataFrame(rows)


def check_published(m: pd.DataFrame) -> pd.DataFrame:
    """Raw and founder probe runs (and zero-shot) must equal the published GATE test tables."""
    rows = []
    for split in SPLITS:
        pub = pd.concat([pd.read_csv(PUBLISHED / g / split / "metrics.csv", dtype={"K": str})
                         for g in ["linear_probe", "headline"]]).drop_duplicates("run").set_index("run")
        ours = m[(m["split"] == split) & m["method"].isin(
            ["linear_probe", "linear_probe+founder", "linear_probe+zeroshot", "linear_probe+zeroshot+founder", "zeroshot"])]
        for r in ours.itertuples():
            if r.run in pub.index:
                rows.append({"split": split, "run": r.run, "phase4": r.macro_F1,
                             "published": pub.loc[r.run, "macro_F1"],
                             "match": bool(np.isclose(r.macro_F1, pub.loc[r.run, "macro_F1"], atol=1e-9))})
    return pd.DataFrame(rows)


def summary(m, changed, integrity, sel):
    def f1(split, method, K):
        r = m[(m["split"] == split) & (m["method"] == method) & (m["K"] == K)]
        return r.iloc[0] if len(r) else None

    lines = ["# Phase 4 test results (post-GATE, single run)\n",
             "Settings frozen on validation and pushed before this run (commit f0b5025). Macro-F1 with "
             "founder-bootstrap 95% CI; Δ vs the raw run at the same K (paired). Random test: 186 faces / "
             "27 founders; targeted: 620 faces.\n",
             f"Integrity: {int(integrity['match'].sum())} of {len(integrity)} raw/founder runs reproduce the "
             "published GATE test tables exactly.\n"]
    verdicts = []
    for group, method in [*GROUPS.items(), ("zeroshot_proj", "zeroshot_proj")]:
        s = sel[group]
        ours, pca, rnd = (tag(x, s["k"], s["recentre"]) for x in ["subspace", "pca", "randdir"])
        Ks = ["-"] if group == "zeroshot_proj" else [str(k) for k in K_VALUES]
        raw_m = "zeroshot" if group == "zeroshot_proj" else method
        rows = []
        for K in Ks:
            for split in SPLITS:
                cell = {"K": K, "split": split}
                for lab, mm in [("raw", raw_m), ("founder", f"{method}+founder"), ("ours", f"{method}+{ours}"),
                                ("PCA", f"{method}+{pca}"), ("random dir.", f"{method}+{rnd}")]:
                    r = f1(split, mm, K)
                    cell[lab] = "—" if r is None else f"{r.macro_F1:.3f}"
                    if lab == "ours" and r is not None:
                        cell["Δ ours vs raw [95% CI]"] = (f"{100 * r.diff_vs_ref:+.1f} [{100 * r.diff_ci_low:+.1f}, "
                                                          f"{100 * r.diff_ci_high:+.1f}]")
                if group == "tip_adapter":
                    c = changed[(changed["split"] == split) & (changed["K"] == K) & (changed["norm"] == ours)]
                    cell["% changed vs zero-shot (ours)"] = f"{100 * c['changed'].iloc[0]:.1f}"
                rows.append(cell)
        t = pd.DataFrame(rows)
        lines += [f"## {group} (ours = {ours}{', vote ' + s['vote'] if s['vote'] else ''})\n", to_md(t) + "\n"]

        # Pre-registered claim rules, at the selection point (K = all; zero-shot: no K).
        K = Ks[-1]
        r = {sp: {lab: f1(sp, mm, K) for lab, mm in [("raw", raw_m), ("ours", f"{method}+{ours}"),
                                                     ("pca", f"{method}+{pca}"), ("rnd", f"{method}+{rnd}")]}
             for sp in SPLITS}
        helps = all(r[sp]["ours"].macro_F1 > r[sp]["raw"].macro_F1 and r[sp]["ours"].macro_F1 > r[sp]["pca"].macro_F1
                    and r[sp]["ours"].macro_F1 > r[sp]["rnd"].macro_F1 for sp in SPLITS)
        sig = [sp for sp in SPLITS if r[sp]["ours"].diff_ci_low > 0]
        v = {"method": group, "K": K, "helps (Δ>0 vs raw and beats both controls, both test sets)": helps,
             "significant vs raw (CI excludes 0)": ", ".join(sig) or "none"}
        if group == "tip_adapter":
            zs = {sp: f1(sp, "zeroshot", "-").macro_F1 for sp in SPLITS}
            ch = changed[(changed["K"] == K) & (changed["norm"] == ours)].set_index("split")["changed"]
            v["memory works (≥5% changed and beats zero-shot, both sets)"] = all(
                ch[sp] >= 0.05 and r[sp]["ours"].macro_F1 > zs[sp] for sp in SPLITS)
        verdicts.append(v)
    lines += ["## Pre-registered claim rules (section 4.4), at the selection point\n",
              to_md(pd.DataFrame(verdicts).fillna("")) + "\n",
              "## Integrity check against the published GATE test tables\n", to_md(integrity.round(4)) + "\n"]
    (RES_OUT / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
