"""Why Tip-Adapter's memory fails, measured (B2.5; Phase 4.4 "mechanism" in EXECUTION_PLAN.md).

Descriptive only: support + validation faces (1,248), test never used, nothing is selected here.
For every feature version it reports what the memory "sees":

  1. Pairwise cosine, averaged over pairs of labelled faces in four groups:
     same / different founder x same / different expression.
  2. Within support: for each support face, its nearest OTHER support face. Share that is the same
     person, has the same expression, or comes from the same camera shot.
  3. Memory vote: for each validation face, its nearest support face (support and validation never
     share a founder, as in the real memory). Share with the right expression (accuracy) and the
     macro-F1 of this 1-nearest-neighbour vote, next to "always neutral".
  4. Variance decomposition (eta squared = between-group / total sum of squares, summed over feature
     dimensions): share of feature variance explained by FOUNDER and by EXPRESSION, each next to its
     permutation baseline (labels shuffled, 200 times: the share explained by chance with that many
     groups), plus expression WITHIN founder (after removing each founder's mean).

Feature versions: the GATE's (none, founder, and its controls global and random founder, the
latter over 10 seeds) and Phase 4's identity-direction removal at every (k, re-centring) selected
in step 2, each with its matched PCA and random-direction controls.

    uv run python scripts/identity_diagnostic.py

Writes results/tables/identity_diagnostic.{csv,md,tex}.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import macro_f1  # noqa: E402
from clip_features import load_features  # noqa: E402
from clip_zeroshot import OUR_CLASSES  # noqa: E402
from identity_norm import RANDDIR_SEEDS, SUBSPACE_MODES, normalise_features, project_features  # noqa: E402
from phase4_memory import BACKBONE, GRID_OUT, VIEW  # noqa: E402
from predictions import ROOT, load_faces, to_md  # noqa: E402

OUT = ROOT / "results" / "tables"
RANDOM_FOUNDER_SEEDS = range(10)
N_PERM = 200
LABELS = {"none": "raw", "founder": "founder mean (GATE)", "global": "global mean (control)",
          "random": "random founder (control)", "subspace": "identity directions (ours)",
          "pca": "PCA directions (control)", "randdir": "random directions (control)"}


def eta_squared(x: np.ndarray, groups: np.ndarray) -> float:
    """Between-group share of the total sum of squares, summed over all feature dimensions."""
    xc = x - x.mean(axis=0)
    total = (xc**2).sum()
    between = sum(len(idx) * (xc[idx].mean(axis=0) ** 2).sum()
                  for idx in pd.Series(np.arange(len(groups))).groupby(groups).indices.values())
    return float(between / total)


def permutation_eta(x, groups, rng) -> float:
    return float(np.mean([eta_squared(x, rng.permutation(groups)) for _ in range(N_PERM)]))


def within_founder(x, founder) -> np.ndarray:
    """Each face minus its founder's mean (over these labelled faces)."""
    out = x.copy()
    for idx in pd.Series(np.arange(len(founder))).groupby(founder).indices.values():
        out[idx] -= x[idx].mean(axis=0)
    return out


def measure(F: np.ndarray, faces: pd.DataFrame, is_sup: np.ndarray, rng) -> dict:
    x = F.astype(np.float64)
    founder, label, shot = faces["founder_id"].to_numpy(), faces["label"].to_numpy(), faces["shot_id"].to_numpy()
    C = x @ x.T
    same_f, same_e = founder[:, None] == founder[None], label[:, None] == label[None]
    off = ~np.eye(len(x), dtype=bool)
    r = {f"cos_{a}_{b}": float(C[off & mf & me].mean())
         for a, mf in [("samefounder", same_f), ("difffounder", ~same_f)]
         for b, me in [("sameexpr", same_e), ("diffexpr", ~same_e)]}

    s, v = np.where(is_sup)[0], np.where(~is_sup)[0]
    Cs = C[np.ix_(s, s)].copy()
    np.fill_diagonal(Cs, -np.inf)
    nn = s[Cs.argmax(axis=1)]
    r["nn_support_same_person"] = float(np.mean(founder[nn] == founder[s]))
    r["nn_support_same_expression"] = float(np.mean(label[nn] == label[s]))
    r["nn_support_same_shot"] = float(np.mean(shot[nn] == shot[s]))

    vote = label[s[C[np.ix_(v, s)].argmax(axis=1)]]
    y = pd.Series(label[v]).map(OUR_CLASSES.index).to_numpy()
    r["vote_accuracy"] = float(np.mean(vote == label[v]))
    r["vote_macro_F1"] = macro_f1(y, pd.Series(vote).map(OUR_CLASSES.index).to_numpy())

    r["eta2_founder"] = eta_squared(x, founder)
    r["eta2_founder_chance"] = permutation_eta(x, founder, rng)
    r["eta2_expression"] = eta_squared(x, label)
    r["eta2_expression_chance"] = permutation_eta(x, label, rng)
    xw = within_founder(x, founder)
    r["eta2_expression_within_founder"] = eta_squared(xw, label)
    r["eta2_expression_within_founder_chance"] = permutation_eta(xw, label, rng)
    return r


def main() -> None:
    faces = pd.concat([pd.read_csv(ROOT / "annotations" / "four_class" / "support_pool.csv").assign(split="support"),
                       load_faces("validation").assign(split="validation")], ignore_index=True)
    shots = pd.read_parquet(ROOT / "data" / "faces" / "founder_faces.parquet", columns=["face_id", "shot_id"])
    faces = faces[["face_id", "founder_id", "label", "split"]].merge(shots, on="face_id", validate="one_to_one")
    is_sup = faces["split"].to_numpy() == "support"
    feats, row_of = load_features(BACKBONE, VIEW)
    rows_ = row_of[faces["face_id"]].to_numpy()

    selected = json.loads((GRID_OUT / "subspace_selected.json").read_text())["selected"]
    settings = sorted({(v["k"], v["recentre"]) for v in selected.values()})
    variants = [("none", "", [normalise_features(feats, row_of, "none")]),
                ("founder", "", [normalise_features(feats, row_of, "founder")]),
                ("global", "", [normalise_features(feats, row_of, "global")]),
                ("random", "10 seeds", [normalise_features(feats, row_of, "random", seed=s)
                                        for s in RANDOM_FOUNDER_SEEDS])]
    for k, rc in settings:
        for mode in SUBSPACE_MODES:
            seeds = RANDDIR_SEEDS if mode == "randdir" else [0]
            variants.append((mode, f"k={k}{', re-centred' if rc else ''}",
                             [project_features(feats, row_of, mode, k, rc, seed=s)[0] for s in seeds]))

    out = []
    for mode, setting, versions in variants:
        ms = [measure(F[rows_], faces, is_sup, np.random.default_rng(0)) for F in versions]
        out.append({"features": LABELS[mode], "mode": mode, "setting": setting, "n_versions": len(ms),
                    **{key: float(np.mean([m[key] for m in ms])) for key in ms[0]}})
        print(f"  {LABELS[mode]} {setting}: done", flush=True)
    d = pd.DataFrame(out)
    always_neutral = float(np.mean(faces.loc[~is_sup, "label"] == "neutral"))
    y = faces.loc[~is_sup, "label"].map(OUR_CLASSES.index).to_numpy()
    neutral_f1 = macro_f1(y, np.zeros_like(y))
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "identity_diagnostic.csv", index=False)
    write_md(d, faces, is_sup, always_neutral, neutral_f1)
    write_tex(d, always_neutral, neutral_f1)


def write_md(d, faces, is_sup, always_neutral, neutral_f1):
    pct = lambda c: (100 * d[c]).map("{:.1f}".format)  # noqa: E731
    name = d["features"] + d["setting"].map(lambda s: f" ({s})" if s else "")
    t1 = pd.DataFrame({"features": name,
                       "same founder, same expr.": d["cos_samefounder_sameexpr"].map("{:.3f}".format),
                       "same founder, diff. expr.": d["cos_samefounder_diffexpr"].map("{:.3f}".format),
                       "diff. founder, same expr.": d["cos_difffounder_sameexpr"].map("{:.3f}".format),
                       "diff. founder, diff. expr.": d["cos_difffounder_diffexpr"].map("{:.3f}".format)})
    t2 = pd.DataFrame({"features": name, "NN same person %": pct("nn_support_same_person"),
                       "NN same expression %": pct("nn_support_same_expression"),
                       "NN same shot %": pct("nn_support_same_shot"),
                       "vote accuracy %": pct("vote_accuracy"), "vote macro-F1": d["vote_macro_F1"].map("{:.3f}".format)})
    fmt = lambda a, b: d[a].map("{:.1%}".format) + " (chance " + d[b].map("{:.1%}".format) + ")"  # noqa: E731
    t3 = pd.DataFrame({"features": name, "founder": fmt("eta2_founder", "eta2_founder_chance"),
                       "expression": fmt("eta2_expression", "eta2_expression_chance"),
                       "expression within founder": fmt("eta2_expression_within_founder",
                                                        "eta2_expression_within_founder_chance")})
    md = [f"# Identity diagnostic (B2.5): what the memory sees\n",
          f"{BACKBONE} {VIEW} features. {int(is_sup.sum())} support + {int((~is_sup).sum())} validation faces "
          f"({faces['founder_id'].nunique()} founders); the test set is not used. Descriptive only: nothing is "
          "selected here. Feature versions with several seeds are averaged.\n",
          "## 1. Average cosine between two labelled faces\n", to_md(t1) + "\n",
          "## 2-3. Nearest neighbours\n",
          "NN = a support face's nearest other support face. Vote = each validation face's nearest support "
          f"face (no shared founders, as in the real memory). Always guessing neutral: accuracy "
          f"{always_neutral:.1%}, macro-F1 {neutral_f1:.3f}.\n", to_md(t2) + "\n",
          "## 4. Share of feature variance explained (η², with permutation baseline)\n",
          "η² = between-group / total sum of squares over all feature dimensions. 'Chance' = mean η² with the "
          f"labels shuffled ({N_PERM} times): with 63 founders, grouping alone explains some variance.\n",
          to_md(t3) + "\n"]
    (OUT / "identity_diagnostic.md").write_text("\n".join(md))
    print("\n".join(md[2:]))


def write_tex(d, always_neutral, neutral_f1):
    keep = d  # every row; trim in the paper, not here (choosing rows by their numbers is cherry-picking)
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Features & \makecell{Cos.\ same\\founder} & \makecell{Cos.\ diff.\ founder,\\same expr.} & "
             r"\makecell{NN same\\person (\%)} & \makecell{Vote\\acc.\ (\%)} & \makecell{$\eta^2$ founder /\\expression (\%)} \\",
             r"\midrule"]
    for r in keep.itertuples():
        same_f = (r.cos_samefounder_sameexpr + r.cos_samefounder_diffexpr) / 2
        name = r.features + (f" ({r.setting})" if r.setting else "")
        lines.append(f"{name} & {same_f:.2f} & {r.cos_difffounder_sameexpr:.2f} & {100 * r.nn_support_same_person:.0f} & "
                     f"{100 * r.vote_accuracy:.0f} & {100 * r.eta2_founder:.0f} / {100 * r.eta2_expression:.1f} \\\\")
    lines += [r"\midrule", f"Always neutral & & & & {100 * always_neutral:.0f} & \\\\", r"\bottomrule", r"\end{tabular}"]
    (OUT / "identity_diagnostic.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
